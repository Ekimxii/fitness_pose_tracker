import assert from 'node:assert/strict';
import {RepCoach} from '../coach.mjs';
const indices = {mouth:9, shoulder:11, elbow:13, wrist:15, hip:23, knee:25, ankle:27};
function points(pose,front) {
  const data=Array.from({length:33},()=>({x:.5,y:.5,visibility:0}));
  for (const [part,[x,y]] of Object.entries(pose)) {
    data[indices[part]]={x,y,visibility:.98};
    data[indices[part]+1]={x:x+(front?.14:.019),y,visibility:.91};
  }
  return data;
}
const fixtures=[
 ['squats', {shoulder:[.43,.21],hip:[.46,.43],knee:[.46,.62],ankle:[.46,.84]}, {shoulder:[.45,.36],hip:[.32,.55],knee:[.53,.68],ankle:[.45,.85]},false,'S2'],
 ['pushups', {shoulder:[.27,.45],elbow:[.27,.61],wrist:[.27,.77],hip:[.50,.58],knee:[.65,.66],ankle:[.80,.74]}, {shoulder:[.27,.63],elbow:[.40,.63],wrist:[.27,.77],hip:[.50,.70],knee:[.65,.70],ankle:[.80,.74]}],
 ['pullups', {mouth:[.50,.39],wrist:[.46,.15],elbow:[.44,.27],shoulder:[.43,.4],hip:[.43,.57],knee:[.43,.71],ankle:[.43,.87]}, {mouth:[.50,.20],wrist:[.46,.15],elbow:[.36,.26],shoulder:[.48,.28],hip:[.48,.45],knee:[.48,.6],ankle:[.48,.75]},true],
 ['situp', {shoulder:[.25,.66],hip:[.44,.69],knee:[.56,.53],ankle:[.68,.70]}, {shoulder:[.39,.48],hip:[.44,.69],knee:[.56,.53],ankle:[.68,.70]}],
 ['jumping_jacks',{shoulder:[.39,.28],elbow:[.37,.39],wrist:[.37,.49],hip:[.40,.53],knee:[.40,.69],ankle:[.43,.87]}, {shoulder:[.39,.28],elbow:[.31,.17],wrist:[.34,.06],hip:[.40,.53],knee:[.36,.69],ankle:[.30,.87]},true]
];
for (const [id,rest,work,front,expected] of fixtures) {
  const counter=new RepCoach(id);let t=0;let result;
  for (const pose of [rest,work,rest]) {
    for (let i=0;i<8;i++) result=counter.update(t+=.06,points(pose,front),800,800).result??result;
  }
  assert.equal(counter.reps,1,id);
  assert.ok(result.checks>0,id);
  if(expected)assert.ok(result.issues.some(x=>x.id===expected),id);
  console.log(id, 'counted 1 rep, ran', result.checks, 'checks. Corrections:',result.issues.map(x=>x.id).join(',')||'none');
}
const [id,rest,work] = fixtures[0];
for (const missing of [false,true]) {
  const counter=new RepCoach(id);let t=0;
  if(missing)for(let i=0;i<8;i++)counter.update(t+=.06,points(rest),800,800);
  for(let i=0;i<8;i++)counter.update(t+=.06,points(work),800,800);
  if(missing)counter.update(t+=.8,undefined,800,800);
  for(let i=0;i<8;i++)counter.update(t+=.06,points(rest),800,800);
  assert.equal(counter.reps,0);
}
console.log('Partial reps and tracking gaps do not increment the count.');
for (const scenario of ['slow inference','partly hidden opposite side']) {
 const counter=new RepCoach('squats');let t=0;
 for (const pose of [rest,work,rest]) {
   for(let frame=0;frame<8;frame++) {
     const data=points(pose);
     if(scenario==='partly hidden opposite side') {
       for(const index of [23,25,27])data[index].visibility=.65;
       data[26].visibility=.55;
     }
     counter.update(t+=scenario==='slow inference'?.65:.06,data,800,800);
   }
 }
 assert.equal(counter.reps,1,scenario);
 console.log(scenario,'passed');
}
