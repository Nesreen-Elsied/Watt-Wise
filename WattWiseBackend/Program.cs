using System.Globalization;
using System.Net.Http.Json;
using System.Text.Json.Serialization;

var builder = WebApplication.CreateBuilder(args);

builder.Services.AddCors(options =>
{
    options.AddPolicy("Frontend", policy =>
        policy
            .WithOrigins(
                "http://localhost:3000",   // React
                "http://localhost:5173",   // Vite
                "http://localhost:4200")   // Angular
            .AllowAnyHeader()
            .AllowAnyMethod());
});

// عنوان الـ API بتاع الموديل (FastAPI)
builder.Services.AddHttpClient<ForecastService>(client =>
{
    client.BaseAddress = new Uri("http://127.0.0.1:8000");
});

var app = builder.Build();

app.UseCors("Frontend");

// صفحة بسيطة للتأكد إن المشروع شغال
app.MapGet("/", () => "WattWise backend is running");

// تجربة سريعة ببيانات ثابتة (تفتحها من المتصفح)
app.MapGet("/api/forecast/demo", async (ForecastService service) =>
{
    var request = new ForecastRequest(
        new DateTime(2026, 12, 11, 19, 0, 0),
        new List<double>
        {
            1.1, 0.9, 0.8, 0.7, 0.7, 0.8, 1.2, 2.1,
            2.5, 1.8, 1.4, 1.3, 1.5, 1.4, 1.2, 1.3,
            1.6, 2.2, 2.8, 3.1, 2.7, 2.0, 1.6, 1.8
        });

    return await service.PredictAsync(request);
});

// الـ endpoint الحقيقي: يستقبل التاريخ وآخر 24 قراءة
app.MapPost("/api/forecast", async (ForecastRequest request, ForecastService service) =>
{
    if (request.Last24Hours is null || request.Last24Hours.Count != 24)
        return Results.BadRequest("لازم ترسل 24 قراءة بالظبط.");

    return await service.PredictAsync(request);
});

// نقرأ القراءات الحقيقية من الـ dataset مرة واحدة
var readings = new SortedDictionary<DateTime, double>();
var csvPath = Path.Combine(AppContext.BaseDirectory, "forecast_features_test.csv");

if (File.Exists(csvPath))
{
    var lines = File.ReadLines(csvPath);
    var header = lines.First().Split(',');
    int iTime = Array.IndexOf(header, "Datetime");
    int iPower = Array.IndexOf(header, "Global_active_power");

    foreach (var line in lines.Skip(1))
    {
        var c = line.Split(',');
        readings[DateTime.Parse(c[iTime], CultureInfo.InvariantCulture)] =
            double.Parse(c[iPower], CultureInfo.InvariantCulture);
    }
}

app.MapGet("/api/forecast/sample", async (string datetime, ForecastService service) =>
{
    if (!DateTime.TryParse(datetime, CultureInfo.InvariantCulture,
            DateTimeStyles.None, out var target))
        return Results.BadRequest("صيغة التاريخ غلط. مثال: 2010-05-10T19:00:00");

    target = new DateTime(target.Year, target.Month, target.Day, target.Hour, 0, 0);

    if (!readings.TryGetValue(target, out var actual))
        return Results.NotFound("الساعة دي مش موجودة في الـ dataset.");

    // آخر 24 ساعة قبلها، لازم كلها موجودة ومتصلة
    var history = new List<double>();
    for (int h = 24; h >= 1; h--)
    {
        if (!readings.TryGetValue(target.AddHours(-h), out var v))
            return Results.BadRequest("فيه ساعات ناقصة قبل الوقت ده في الـ dataset. جرّب وقت تاني.");
        history.Add(v);
    }

    var request = new ForecastRequest(target, history);
    var result = await service.PredictRawAsync(request);
    if (result is null)
        return Results.Problem("تعذر الاتصال بالموديل. تأكد إن uvicorn شغال.", statusCode: 503);

    return Results.Ok(new
    {
        timestamp = target,
        predicted_kW = result.PredictedPowerKw,
        actual_kW = Math.Round(actual, 4),
        error_kW = Math.Round(actual - result.PredictedPowerKw, 4)
    });
});

List<AnomalyDto>? anomalyCache = null;
var anomalyLock = new SemaphoreSlim(1, 1);

app.MapGet("/api/anomalies", async (ForecastService service, int limit = 10) =>
{
    await anomalyLock.WaitAsync();
    try
    {
        if (anomalyCache is null)
        {
            var found = new List<AnomalyDto>();

            var candidates = readings.Keys
                .Where(t => Enumerable.Range(1, 24).All(h => readings.ContainsKey(t.AddHours(-h))))
                .ToList();

            foreach (var t in candidates.Where((_, i) => i % 6 == 0))
            {
                var history = Enumerable.Range(1, 24).Reverse()
                    .Select(h => readings[t.AddHours(-h)]).ToList();

                var result = await service.PredictRawAsync(new ForecastRequest(t, history));
                if (result is null)
                    return Results.Problem("تعذر الاتصال بالموديل.", statusCode: 503);

                var actual = readings[t];
                var error = actual - result.PredictedPowerKw;
                var abs = Math.Abs(error);

                if (abs >= 1.0)
                {
                    found.Add(new AnomalyDto(
                        t,
                        Math.Round(actual, 4),
                        Math.Round(result.PredictedPowerKw, 4),
                        Math.Round(error, 4),
                        abs >= 1.5 ? "Critical" : "Warning"));
                }
            }

            anomalyCache = found.OrderByDescending(a => Math.Abs(a.Error)).ToList();
        }
    }
    finally
    {
        anomalyLock.Release();
    }

    return Results.Ok(anomalyCache.Take(limit));
});


app.MapGet("/api/overview", async (ForecastService service) =>
{
    // آخر يوم كامل (24 ساعة) في الـ dataset
    var day = readings.Keys.Max().Date;
    bool Complete(DateTime d) =>
        Enumerable.Range(0, 24).All(h => readings.ContainsKey(d.AddHours(h)));
    while (!Complete(day)) day = day.AddDays(-1);

    var hours = Enumerable.Range(0, 24)
        .Select(h => new { hour = h, kW = Math.Round(readings[day.AddHours(h)], 4) })
        .ToList();

    var current = day.AddHours(23);
    var history = Enumerable.Range(1, 24).Reverse()
        .Select(h => readings[current.AddHours(-h)]).ToList();

    var result = await service.PredictRawAsync(new ForecastRequest(current, history));
    if (result is null)
        return Results.Problem("تعذر الاتصال بالموديل.", statusCode: 503);

    var actual = readings[current];
    var error = actual - result.PredictedPowerKw;
    var abs = Math.Abs(error);

    return Results.Ok(new
    {
        date = day,
        current_kW = Math.Round(actual, 3),
        predicted_kW = Math.Round(result.PredictedPowerKw, 3),
        error_kW = Math.Round(error, 3),
        total_kWh = Math.Round(hours.Sum(x => x.kW), 2),
        status = abs >= 1.5 ? "Critical" : abs >= 1.0 ? "Warning" : "Normal",
        hours
    });
});

var chartCache = new Dictionary<string, object>();

app.MapGet("/api/anomaly-chart", async (ForecastService service, string start = "2010-02-19", int days = 7) =>
{
    if (!DateTime.TryParse(start, CultureInfo.InvariantCulture, DateTimeStyles.None, out var from))
        return Results.BadRequest("صيغة التاريخ غلط. مثال: 2010-02-19");

    from = from.Date;
    days = Math.Clamp(days, 1, 14);
    var key = $"{from:yyyy-MM-dd}-{days}";

    if (chartCache.TryGetValue(key, out var cached))
        return Results.Ok(cached);

    var points = new List<object>();
    int critical = 0, warning = 0;

    for (int i = 0; i < days * 24; i++)
    {
        var t = from.AddHours(i);
        if (!readings.TryGetValue(t, out var actual)) continue;

        var history = new List<double>();
        for (int h = 24; h >= 1; h--)
        {
            if (readings.TryGetValue(t.AddHours(-h), out var v)) history.Add(v);
        }

        double? predicted = null;
        double? error = null;
        string status = "Normal";

        if (history.Count == 24)
        {
            var result = await service.PredictRawAsync(new ForecastRequest(t, history));
            if (result is null)
                return Results.Problem("تعذر الاتصال بالموديل.", statusCode: 503);

            predicted = Math.Round(result.PredictedPowerKw, 4);
            error = Math.Round(actual - result.PredictedPowerKw, 4);
            var abs = Math.Abs(error.Value);

            if (abs >= 1.5) { status = "Critical"; critical++; }
            else if (abs >= 1.0) { status = "Warning"; warning++; }
        }

        points.Add(new
        {
            time = t,
            actual_kW = Math.Round(actual, 4),
            predicted_kW = predicted,
            error_kW = error,
            status
        });
    }

    var response = new
    {
        start = from,
        days,
        critical,
        warning,
        status = critical > 0 ? "Critical" : warning > 0 ? "Warning" : "Normal",
        points
    };

    chartCache[key] = response;
    return Results.Ok(response);
});

app.MapGet("/api/forecast/next24", async (ForecastService service) =>
{
    // آخر ساعة في الـ dataset هي نقطة البداية
    var anchor = readings.Keys.Max();

    // آخر 24 ساعة حقيقية (لازم تكون متصلة)
    var history = new List<double>();
    for (int h = 23; h >= 0; h--)
    {
        if (!readings.TryGetValue(anchor.AddHours(-h), out var v))
            return Results.BadRequest("فيه ساعات ناقصة في آخر 24 ساعة من الـ dataset.");
        history.Add(v);
    }

    // توقع 24 ساعة، كل توقع بيدخل في حساب اللي بعده
    var window = new List<double>(history);
    var forecast = new List<(DateTime Time, double Kw)>();

    for (int i = 1; i <= 24; i++)
    {
        var t = anchor.AddHours(i);
        var result = await service.PredictRawAsync(new ForecastRequest(t, window));
        if (result is null)
            return Results.Problem("تعذر الاتصال بالموديل.", statusCode: 503);

        var p = result.PredictedPowerKw;
        forecast.Add((t, p));
        window.RemoveAt(0);
        window.Add(p);
    }

    var peak = forecast.OrderByDescending(f => f.Kw).First();

    return Results.Ok(new
    {
        anchor,
        total_kWh = Math.Round(forecast.Sum(f => f.Kw), 2),
        next_hour_kW = Math.Round(forecast[0].Kw, 3),
        peak_time = peak.Time,
        peak_kW = Math.Round(peak.Kw, 3),
        history = history.Select((v, i) => new { time = anchor.AddHours(i - 23), kW = Math.Round(v, 4) }),
        forecast = forecast.Select(f => new { time = f.Time, kW = Math.Round(f.Kw, 4) })
    });
});

app.MapGet("/api/recommendations", async (ForecastService service) =>
{
    if (readings.Count < 25)
        return Results.Problem("Not enough readings in the dataset.");

    var anchor = readings.Keys.Max();

    // Get the previous 24 actual readings
    var history = new List<double>();

    for (int h = 24; h >= 1; h--)
    {
        if (!readings.TryGetValue(anchor.AddHours(-h), out var value))
            return Results.BadRequest("Missing historical readings.");

        history.Add(value);
    }

    // Check the latest actual reading for anomalies
    var currentResult = await service.PredictRawAsync(
        new ForecastRequest(anchor, history));

    if (currentResult is null)
        return Results.Problem("Could not connect to the AI model.", statusCode: 503);

    var actual = readings[anchor];
    var error = actual - currentResult.PredictedPowerKw;
    var absError = Math.Abs(error);

    // Generate the next 24-hour forecast
    var window = new List<double>(history);
    var forecast = new List<double>();

    for (int i = 1; i <= 24; i++)
    {
        var result = await service.PredictRawAsync(
            new ForecastRequest(anchor.AddHours(i), window));

        if (result is null)
            return Results.Problem("Could not connect to the AI model.", statusCode: 503);

        forecast.Add(result.PredictedPowerKw);

        window.RemoveAt(0);
        window.Add(result.PredictedPowerKw);
    }

    var recommendations = new List<object>();

    // Rule 1: Critical anomaly
    if (absError >= 1.5)
    {
        recommendations.Add(new
        {
            title = "Critical Energy Consumption",
            description = "An unusual difference was detected between actual and predicted consumption.",
            priority = "High",
            reason = $"Actual: {actual:F2} kW, Predicted: {currentResult.PredictedPowerKw:F2} kW",
            suggestedAction = "Check high-power appliances and inspect their operating conditions."
        });
    }
    // Rule 2: Warning anomaly
    else if (absError >= 1.0)
    {
        recommendations.Add(new
        {
            title = "Unusual Energy Consumption",
            description = "Your consumption differs noticeably from the model prediction.",
            priority = "Medium",
            reason = $"Consumption error: {absError:F2} kW",
            suggestedAction = "Monitor your appliances and review their electricity usage."
        });
    }

    // Rule 3: Peak consumption
    var average = forecast.Average();
    var peak = forecast.Max();

    if (peak >= average * 1.25)
    {
        recommendations.Add(new
        {
            title = "Upcoming Peak Consumption",
            description = "A high-consumption period is expected in the next 24 hours.",
            priority = "Medium",
            reason = $"Peak: {peak:F2} kW, Average: {average:F2} kW",
            suggestedAction = "Move flexible appliance usage to hours with lower predicted consumption."
        });
    }

    // Rule 4: General energy-saving advice
    recommendations.Add(new
    {
        title = "Save Energy",
        description = "Small changes in daily habits can reduce electricity consumption.",
        priority = "Low",
        reason = "General energy-saving recommendation.",
        suggestedAction = "Turn off unused appliances and avoid leaving devices on standby."
    });

    return Results.Ok(new
    {
        data_timestamp = anchor,
        recommendations
    });
});
app.Run();

// ---------- الكلاسات ----------

// الكلاس اللي بينادي الـ API بتاع الموديل
class ForecastService(HttpClient http)
{
    public async Task<IResult> PredictAsync(ForecastRequest request)
    {
        try
        {
            var response = await http.PostAsJsonAsync("/predict", request);

            if (!response.IsSuccessStatusCode)
            {
                var error = await response.Content.ReadAsStringAsync();
                return Results.Problem($"Model API error: {error}", statusCode: 502);
            }

            var result = await response.Content.ReadFromJsonAsync<ForecastResponse>();
            return Results.Ok(result);
        }
        catch (HttpRequestException)
        {
            return Results.Problem(
                "Could not reach the model API. Is uvicorn running?",
                statusCode: 503);
        }
    }

    public async Task<ForecastResponse?> PredictRawAsync(ForecastRequest request)
    {
        try
        {
            var response = await http.PostAsJsonAsync("/predict", request);
            if (!response.IsSuccessStatusCode) return null;
            return await response.Content.ReadFromJsonAsync<ForecastResponse>();
        }
        catch (HttpRequestException)
        {
            return null;
        }
    }
}

record ForecastRequest(
    [property: JsonPropertyName("timestamp")] DateTime Timestamp,
    [property: JsonPropertyName("last_24_hours")] List<double> Last24Hours);

record ForecastResponse(
    [property: JsonPropertyName("timestamp")] DateTime Timestamp,
    [property: JsonPropertyName("predicted_power_kW")] double PredictedPowerKw);
record AnomalyDto(
    [property: JsonPropertyName("timestamp")] DateTime Timestamp,
    [property: JsonPropertyName("actual_kW")] double Actual,
    [property: JsonPropertyName("predicted_kW")] double Predicted,
    [property: JsonPropertyName("error_kW")] double Error,
    [property: JsonPropertyName("status")] string Status);
