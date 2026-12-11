@echo off
set BASE=%~dp0

start "Model API" /d "%BASE%AI project" cmd /k venv\Scripts\python.exe -m uvicorn app:app
start "Backend" /d "%BASE%WattWiseBackend" cmd /k dotnet run --urls http://localhost:5055
start "Frontend" /d "%BASE%Frontend" cmd /k python -m http.server 3000

timeout /t 15 >nul
start http://localhost:3000