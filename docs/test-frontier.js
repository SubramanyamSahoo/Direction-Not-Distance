'use strict';
const a=require('./research-labs.js'), assert=require('node:assert/strict');
let seed=12;const r=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/2**32*4-2;};
for(let i=0;i<500;i++){
 let g=Array.from({length:8},r),u=Array.from({length:8},r),cm=a.cm(g,u),gd=a.apply(g,u,'gd'),rd=a.apply(g,u,'rd',i),nm=a.apply(g,u,'nm');
 assert.ok(a.D(g,gd)<=a.D(g,cm)+1e-9);assert.ok(Math.abs(a.N(a.B(u,gd))-a.N(a.B(u,cm)))<1e-9);assert.equal(rd.filter(x=>x===0).length,cm.filter(x=>x===0).length);assert.ok(Math.abs(a.N(nm)-a.N(cm))<1e-9);
 for(let m of ['cm','gp','group','raw']){let v=a.lora(r()*3,.2,m);assert.ok(a.N(a.B(v.w.flat(),v.wr.flat()))<1e-9);if(m!=='cm')assert.ok(v.difference<1e-9);if(m!=='raw')assert.ok(v.linear<=1e-9);}
}
for(const c of ['utility','curvature','gradient','basis'])assert.ok(a.failure(c,1,Math.PI/4).ok,c);
console.log('500 frontier cases and all four counterexamples passed.');
