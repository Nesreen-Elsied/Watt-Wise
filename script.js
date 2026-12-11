document.getElementById('rows').innerHTML=[['26.38','197.50','r','Critical'],['20.26','197.60','y','Warning'],['25.73','197.60','g','Normal'],['25.32','197.80','g','Normal']].map(([p,v,c,s])=>`<tr><td>2026-11-29 14:00<td><b>${p}</b><td>${v}<td><span class="pill ${c}">${s}</span></tr>`).join('');
document.querySelectorAll('svg[data-y]').forEach(s=>{
  const [y0,step,x1,x2]=s.dataset.g.split(',').map(Number),[ax,gap,ay]=s.dataset.a.split(',').map(Number);
  let h=s.dataset.y.split(',').map((t,i)=>`<path d="M${x1} ${y0+i*step}H${x2}" stroke="#1e293b"/><text x="${x1-6}" y="${y0+i*step+3}" text-anchor="end">${t}</text>`).join('');
  h+=s.dataset.x.split(',').map((t,i)=>`<text x="${ax+i*gap}" y="${ay}">${t}</text>`).join('');
  s.insertAdjacentHTML('afterbegin',h);
});
const names={overview:'Overview',forecasting:'Forecasting',anomalies:'Anomaly Detection'};
function show(){
  const v=names[location.hash.slice(1)]?location.hash.slice(1):'overview';
  document.querySelectorAll('section').forEach(s=>s.classList.toggle('on',s.id===v));
  document.querySelectorAll('nav a').forEach(a=>a.hash==='#'+v?a.setAttribute('aria-current','page'):a.removeAttribute('aria-current'));
  document.getElementById('title').textContent=names[v];
  document.getElementById('actions').hidden=v!=='forecasting';
}
addEventListener('hashchange',show);show();
document.getElementById('predict').onclick=()=>{
  if(!matchMedia('(prefers-reduced-motion:reduce)').matches)document.getElementById('pred').animate([{opacity:0},{opacity:1}],900);
};
