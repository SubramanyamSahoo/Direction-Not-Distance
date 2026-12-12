'use strict';
const assert=require('node:assert/strict');
const M=require('./app.js');
const close=(a,b)=>assert.ok(Math.abs(a-b)<1e-9,`${a} != ${b}`);
let state=1;const rand=()=>{state=(1664525*state+1013904223)>>>0;return 4*(state/2**32)-2;};
for(let k=0;k<500;k++){
 const g=Array.from({length:8},rand),u=Array.from({length:8},rand),m=M.mass(g,u),cm=M.coordinate(g,u),gp=M.projection(g,u),nm=M.control(g,u,'nm');
 close(M.dot(g,u),m.net);close(M.dot(g,cm),-m.m);assert.ok(M.dot(g,gp)<=1e-9);close(M.dot(g,gp),Math.min(0,m.net));close(M.norm(nm),M.norm(cm));
 assert.ok(cm.every((x,i)=>g[i]*x<=0));let last=-1;for(const size of [8,4,2,1]){const v=M.groupControl(g,u,size),distance=M.norm(M.sub(u,v));assert.ok(distance>=last-1e-9);last=distance;for(let i=0;i<8;i+=size)assert.ok(M.dot(g.slice(i,i+size),v.slice(i,i+size))<=1e-9);}
 const x=g.slice(0,2),y=u.slice(0,2),t=rand(),xr=M.rotate(x,t),yr=M.rotate(y,t),back=M.rotate(M.coordinate(xr,yr),-t);close(M.dot(x,y),M.dot(xr,yr));assert.ok(M.dot(x,back)<=1e-9);
 const r=M.phaseCalculation(u,g,cm,0.7,'cm');close(r.exact,r.linear+0.5*M.dot(r.v,r.v));
}
assert.deepEqual(M.control([1,1],[0,0],'nm'),[0,0]);assert.equal(M.mass([0,0],[1,2]).k,null);assert.deepEqual(M.coordinate([1,0],[1,2]),[0,2]);
const p=M.softmax([1,0,-1]),q=M.softmax([1,0,4]);close(Math.log(p[0]/p[1]),Math.log(q[0]/q[1]));assert.ok(q[2]>q[0]);
console.log('Passed: 500 deterministic cases, nested group feasibility, norm matching, rotation, quadratic remainder, zero edge cases, and proxy gap.');
