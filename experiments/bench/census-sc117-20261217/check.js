
const sections=[...document.querySelectorAll('section')],buttons=[...document.querySelectorAll('nav button')];
function show(id){sections.forEach(el=>el.hidden=el.id!==id);buttons.forEach(el=>el.setAttribute('aria-pressed',String(el.dataset.mode===id)))}
buttons.forEach(el=>el.onclick=()=>show(el.dataset.mode));show(buttons[0].dataset.mode);
sections.forEach(el=>{const body=el.querySelector('.kernels tbody'),items=[...body.rows],input=el.querySelector('input'),sel=el.querySelector('select');
 input.oninput=()=>items.forEach(tr=>tr.hidden=!tr.cells[0].textContent.toLowerCase().includes(input.value.trim().toLowerCase()));
 sel.onchange=()=>items.sort((a,b)=>Number(b.dataset[sel.value])-Number(a.dataset[sel.value])).forEach(tr=>body.append(tr));
});
