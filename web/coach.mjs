import rules from './rules.mjs';

export const exercises = [
  {id:'squats', name:'Squats', group:'Lower body', view:'Side', ready:'Stand tall to start', tip:'Stand sideways and keep your hips, knees, and feet visible.'},
  {id:'pushups', name:'Push-ups', group:'Upper body', view:'Side', ready:'Start in a high plank', tip:'Set the camera low and sideways so it can see you from shoulders to feet.'},
  {id:'pullups', name:'Pull-ups', group:'Upper body', view:'Front', ready:'Start with arms extended', tip:'Face the camera and frame your hands, upper body, and feet.'},
  {id:'situp', name:'Sit-ups', group:'Core', view:'Side', ready:'Start lying down', tip:'Set the camera low and sideways so your shoulders, knees, and feet are visible.'},
  {id:'jumping_jacks', name:'Jumping jacks', group:'Full body', view:'Front', ready:'Start with feet together', tip:'Face the camera with enough room for your hands overhead and feet out wide.'},
];

const cueText={
  'shallow depth':'Lower your hips a little farther',
  'too deep':'Stop a little higher',
  'too upright, lean forward slightly':'Lean forward slightly',
  'excessive forward lean':'Keep your chest lifted',
  'knees too far past toes':'Try sitting your hips back slightly',
  'knees caving inward':'Keep knees in line with your toes',
  'arms not fully extended':'Extend your arms at the top',
  'not low enough':'Lower your chest a little farther',
  'hips sagging':'Lift your hips into line',
  'hips piked':'Lower your hips into line',
  'arms not fully extended at bottom':'Extend your arms at the bottom',
  'chin not over the bar':'Bring your chin higher',
  'swinging or kipping':'Keep your lower body still',
  'not sitting up to vertical':'Sit up a little taller',
  'not lowering all the way':'Lower your shoulders to the floor',
  'legs too straight':'Keep your knees bent',
  'feet not wide enough':'Land with your feet a little wider',
  'arms not fully overhead':'Reach your arms overhead',
  'feet not returning together':'Bring your feet back together',
  'arms not returning to sides':'Return your arms to your sides'
};
const joint={shoulder:11,elbow:13,wrist:15,hip:23,knee:25,ankle:27,mouth:9};
const diff=(a,b)=>[a[0]-b[0],a[1]-b[1]];
const dist=(a,b)=>Math.hypot(...diff(a,b));
const mid=(a,b)=>[(a[0]+b[0])/2,(a[1]+b[1])/2];
const angle=(a,b,c)=>{
  const x=diff(a,b),y=diff(c,b),n=Math.hypot(...x)*Math.hypot(...y);
  return n>1e-8?Math.acos(Math.max(-1,Math.min(1,(x[0]*y[0]+x[1]*y[1])/n)))*180/Math.PI:NaN;
};
const tilt=(a,b)=>Math.atan2(Math.abs(a[0]-b[0]),a[1]-b[1])*180/Math.PI;
const arm=b=>angle(b('shoulder'),b('elbow'),b('wrist'));
const leg=b=>angle(b('hip'),b('knee'),b('ankle'));
const raise=b=>angle(b('elbow'),b('shoulder'),b('hip'));
const thigh=b=>tilt(b('knee'),b('hip'));
const torso=b=>tilt(b('hip'),b('shoulder'));
const rise=b=>{const d=diff(b('shoulder'),b('hip'));return Math.atan2(-d[1],-d[0]*(b('ankle')[0]>=b('hip')[0]?1:-1))*180/Math.PI;};
const distBoth=(b,name)=>dist(b(name,0),b(name,1));
const midpoint=(b,name)=>mid(b(name,0),b(name,1));
const width=b=>distBoth(b,'ankle')/distBoth(b,'shoulder');
const chin=b=>(midpoint(b,'mouth')[1]-midpoint(b,'wrist')[1])/dist(midpoint(b,'shoulder'),midpoint(b,'hip'));
const cave=b=>{
 const h=b('hip'), k=b('knee'), a=b('ankle'), axis=diff(a,h);
 const cross=p=>{const d=diff(p,h);return axis[0]*d[1]-axis[1]*d[0];};
 return (180-angle(h,k,a))*(cross(k)*cross(midpoint(b,'hip'))>0?1:-1);
};
const hipIssue=b=>{
 const s=b('shoulder'),h=b('hip'),a=b('ankle');
 const y=s[1]+(h[0]-s[0])*(a[1]-s[1])/(a[0]-s[0]+1e-9);
 return h[1]>y?'hips sagging':'hips piked';
};
const measures={
 S2:thigh,S3:torso,S4:b=>tilt(b('ankle'),b('knee')),S5:cave,
 P1:arm,P2:arm,P3:b=>angle(b('shoulder'),b('hip'),b('ankle')),
 U1:arm,U2:chin,U3:torso,T1:rise,T2:rise,T3:leg,J1:width,J2:raise,J3:width,J4:raise
};
const visible=(p,i)=>p[i]&&p[i][2]>=.6&&p[i][0]>=0&&p[i][0]<=1&&p[i][1]>=0;
const seen=(p,keys,side)=>keys.every(k=>visible(p,joint[k]+side));
const nearSide=(p,keys)=>{
 const score=s=>keys.reduce((sum,k)=>sum+(p[joint[k]+s]?.[2]||0),0);
 return score(1)>score(0)?1:0;
};
const body=(p,side,used=[])=> (k,s=side)=>{const i=joint[k]+s;used.push(i);return p[i];};

export function assess(exercise,pose,p,baseline){
 const viewBody=body(p,0);
 const view=distBoth(viewBody,'shoulder')/dist(midpoint(viewBody,'shoulder'),midpoint(viewBody,'hip'))>=.4?'front':'side';
 const sides=view==='front'?[0,1]:[nearSide(p,['shoulder','hip','knee','ankle','elbow','wrist'])];
 return rules.filter(r=>r.exercise===exercise&&r.pose.includes(pose)&&r.view.includes(view)).flatMap(r=>{
   const results=sides.flatMap(s=>{
     const used=[], b=body(p,s,used);
     let val=measures[r.id](b);
     if(r.id==='S5'){
       if(!baseline)return [];
       const baseUsed=[];
       val-=measures.S5(body(baseline,s,baseUsed));
       if(!baseUsed.every(i=>visible(baseline,i)))return [];
     }
     if(!used.every(i=>visible(p,i))||!Number.isFinite(val))return [];
     let [issue,past]=r.lo!==null&&val<r.lo?[r.low,r.lo-val]:r.hi!==null&&val>r.hi?[r.high,val-r.hi]:['',0];
     if(r.id==='P3'&&issue)issue=hipIssue(b);
     const severity=issue?Math.min(1,past/(r.unit==='deg'?30:.5)):0;
     return [{id:r.id,label:r.label,part:r.part,issue,text:cueText[issue],severity}];
   }).sort((a,b)=>b.severity-a.severity);
   return results.slice(0,1);
 });
}

const motion = {
  squats: { measure: b => 180 - leg(b), keys: ['hip', 'knee', 'ankle'], rest: 20, move: 48, depth: thigh, label: 'Knee bend' },
  pushups: { measure: b => 180 - arm(b), keys: ['shoulder', 'elbow', 'wrist'], rest: 34, move: 54, label: 'Elbow bend' },
  pullups: { measure: b => 180 - arm(b), keys: ['shoulder', 'elbow', 'wrist'], rest: 34, move: 60, label: 'Elbow bend' },
  situp: { measure: rise, keys: ['shoulder', 'hip', 'ankle'], rest: 31, move: 55, label: 'Torso rise' },
  jumping_jacks: { measure: raise, keys: ['shoulder', 'elbow', 'hip'], rest: 49, move: 106, both: true, label: 'Arm raise' }
};

export class RepCoach {
  constructor(id) {
    this.id = id;
    this.config = motion[id];
    this.reps = 0;
    this.lastFrame = null;
    this.resetMovement();
  }

  resetMovement() {
    this.phase = 'waiting';
    this.samples = [];
    this.start = null;
    this.peak = null;
    this.baseline = null;
    this.missingSince = null;
  }

  update(t, landmarks, width, height) {
    // A slow inference call is different from a frame with a missing person.
    if (this.lastFrame !== null && t - this.lastFrame > 2) this.resetMovement();
    this.lastFrame = t;
    const p = landmarks?.map(l => [
      l.x, l.y * height / width,
      l.y >= 0 && l.y <= 1 ? (l.visibility ?? 1) : 0
    ]);
    const required = [...new Set(['shoulder', 'hip', 'knee', 'ankle', ...this.config.keys])];
    const candidates = p ? [0, 1].filter(side => seen(p, required, side)) : [];
    const complete = this.config.both ? candidates.length === 2 : candidates.length > 0;
    if (!complete) {
      if (this.missingSince === null) this.missingSince = t;
      if (t - this.missingSince >= 0.5 || this.phase === 'work') this.resetMovement();
      const bestSide = p ? nearSide(p, required) : 0;
      const missing = p ? required.filter(key => !seen(p, [key], bestSide)) : [];
      return { seen: false, phase: this.phase, reason: missing.length
        ? 'Keep your ' + missing.join(', ') + ' visible.'
        : 'Step back until your whole body is visible.' };
    }
    this.missingSince = null;

    // Choose a side only from those whose required joints are all visible.
    const side = candidates.reduce((best, candidate) => {
      const confidence = s => required.reduce((sum, key) => sum + p[joint[key] + s][2], 0);
      return confidence(candidate) > confidence(best) ? candidate : best;
    });
    const b = body(p, side);
    const value = this.config.both
      ? (this.config.measure(body(p, 0)) + this.config.measure(body(p, 1))) / 2
      : this.config.measure(b);
    if (!Number.isFinite(value)) return { seen: false, phase: this.phase, reason: 'Move back so your joints are distinct.' };

    // Smooth a short time window so low frame rates do not add seconds of lag.
    this.samples.push({ t, value });
    this.samples = this.samples.filter(sample => t - sample.t <= 0.2).slice(-5);
    const values = this.samples.map(sample => sample.value).sort((a, b) => a - b);
    const smoothed = values[Math.floor(values.length / 2)];
    let result;
    if (smoothed <= this.config.rest) {
      if (this.phase === 'work' && t - this.start >= 0.3 && this.peak) {
        const restPose = ['squats', 'pushups'].includes(this.id) ? 'up' : 'down';
        const checks = [
          ...assess(this.id, restPose === 'up' ? 'down' : 'up', this.peak.p, this.baseline),
          ...assess(this.id, restPose, p, this.baseline)
        ];
        const byRule = new Map();
        for (const check of checks) {
          if (check.severity >= 1 / 3 && check.severity > (byRule.get(check.id)?.severity ?? 0)) {
            byRule.set(check.id, check);
          }
        }
        result = {
          rep: ++this.reps,
          checks: checks.length,
          issues: [...byRule.values()].sort((a, b) => b.severity - a.severity)
        };
      }
      this.phase = 'rest';
      this.start = t;
      this.peak = null;
      this.baseline = p;
    } else if (this.phase === 'rest' && smoothed >= this.config.move) {
      this.phase = 'work';
    }
    if (this.phase !== 'waiting' && smoothed > this.config.rest) {
      const depth = this.config.depth ? this.config.depth(b) : value;
      if (!this.peak || depth > this.peak.value) this.peak = { p, value: depth };
    }
    return {
      seen: true, phase: this.phase, result,
      measurement: this.config.label + ' ' + Math.round(smoothed) + '°',
      restTarget: this.config.rest
    };
  }
}

export const skeleton=[[11,12],[11,13],[13,15],[12,14],[14,16],[11,23],[12,24],[23,24],[23,25],[25,27],[24,26],[26,28],[27,31],[28,32],[0,11],[0,12]];
