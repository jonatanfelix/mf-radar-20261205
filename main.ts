// Inference-only specialist outcome/count model. The fitted parameters are data in model.json.
const fs = require('node:fs');
const path = require('node:path');
const model = require('./model.json');
// Fitted curve values are numeric data. Reconstruct the regular grid once.
const {scale,deltas}=model.curve;
model.curve.values=deltas.map(row=>{
  let value=0;
  return row.map(d=>{value+=d;return value/scale});
});
const sum = values => values.reduce((a,b) => a+b,0);
const mean = values => sum(values)/Math.max(1,values.length);
const clip = (x,a,b) => Math.max(a,Math.min(b,x));
const log = Math.log, lg = Math.log1p, exp = Math.exp;
function median(values) {
  const a = [...values].sort((x,y)=>x-y), n = a.length;
  return n ? (a[(n-1)>>1]+a[n>>1])/2 : 0;
}
function slope(values) {
  const center=(values.length-1)/2;
  let numerator=0,denominator=0;
  for(let i=0;i<values.length;i++){
    numerator+=(i-center)*lg(values[i]);
    denominator+=(i-center)**2;
  }
  return numerator/(denominator||1);
}
// A robust line uses median pairwise slopes, and a median intercept at the final day.
function line(y,indices=y.map((_,i)=>i)){
  const slopes=[];
  for(let i=0;i<indices.length;i++)for(let j=i+1;j<indices.length;j++){
    const a=indices[i],b=indices[j];
    slopes.push((y[b]-y[a])/(b-a));
  }
  const t=median(slopes);
  return [t,median(indices.map(i=>y[i]+t*(y.length-1-i)))];
}
function features(game,drift){
  const a=game.daily_visits.slice(-Math.min(14,game.days_since_release));
  const y=a.map(lg), n=y.length;
  let [t,b]=line(y);
  const residual=y.map((v,i)=>v-b-t*(i-n+1));
  const mad=median(residual.map(v=>Math.abs(v-median(residual))));
  const clean=y.map((_,i)=>i).filter(i=>
    residual[i]<=Math.max(log(2.2),3.5*mad)&&residual[i]>=-Math.max(log(3),4*mad));
  if(clean.length>=Math.min(4,n))[t,b]=line(y,clean);
  const [t7,b7]=line(y.slice(-7));
  const level=.65*b+.35*clip(b7,b-1,b+1);
  const z=y.map((v,i)=>v-b-t*(i-n+1));
  const error=median(z.map(Math.abs));
  const noise=Math.max(.12,1.4826*error);
  const info=n*(n*n-1)/12, priorSD=.085;
  const shrink=info/(info+(noise/priorSD)**2);
  const adjusted=clip(t*shrink+drift*(1-shrink),-.15,.25);
  const recentN=Math.min(7,n), inf7=recentN*(recentN*recentN-1)/12;
  const recent=clip((t7*inf7+drift*(noise/priorSD)**2)/(inf7+(noise/priorSD)**2),-.15,.25);
  const fitted=.75*adjusted+.25*recent;
  let rate=0,cum=0;
  for(let d=1;d<=30;d++){cum+=fitted*exp(-d/35);rate+=exp(level+cum)}
  const peak=Math.max(...a), peakPos=a.indexOf(peak)/(n-1||1);
  const peakFade=lg(peak)-lg(mean(a.slice(-Math.min(3,n))));
  const past=Math.max(0,game.visits-sum(a));
  const priorRate=lg(past/Math.max(1,game.days_since_release-n));
  const lastRate=lg(median(a.slice(-3))),launch=+(n<=4),age7=+(n<=7);
  const fav=lg(100*(game.favorites/(game.visits||1))),session=lg(game.avg_session_min);
  const half=Math.ceil(n/2);
  const earlier=lg(mean(a.slice(0,half))),later=lg(mean(a.slice(-half)));
  const x=[level,adjusted,recent,shrink,mean(y.slice(1).map((v,i)=>+(v>y[i]))),
    error,Math.max(...z),z.at(-1),peakFade,peakPos,fav,session,lg(game.days_since_release),
    launch,age7,lg(game.visits),log((100001-game.visits)/100000),
    log((rate+1)/(100001-game.visits)),lg(n),drift,lastRate-priorRate,later-earlier,
    level*adjusted,fav*adjusted,session*adjusted,priorRate];
  return x.concat([x[13]*x[0],x[13]*x[10],x[13]*x[11],x[13]*x[19],
    x[14]*x[1],x[14]*x[17],(1-x[14])*x[19]*x[1],x[19]*x[10],
    x[19]*x[11],x[19]*x[0],x[13]*x[9],x[1]*x[5]]);
}
// Smoothed age-specific log-odds of exceeding the future-visit threshold.
function residualLogOdds(age,x){
  const curve=model.curve, band=age<=4?0:age<=13?1:2;
  const a=curve.values[band], t=clip((x-curve.lo)/curve.step,0,a.length-1), i=Math.floor(t);
  return a[i]+(a[Math.min(i+1,a.length-1)]-a[i])*(t-i);
}
function dot(weights,x){
  let value=weights[0];
  for(let i=0;i<x.length;i++)value+=weights[i+1]*x[i];
  return value;
}
const support={none:[0],quiet:[2,3,4],normal:[4,5,6,7,8],viral:[11,12,13,14,15,16,17,18]};
// The count model predicts independent Bernoulli probabilities. Convolve
// them exactly through the largest documented breakout count, in log space.
// For independent Bernoulli trials, P(M=m)/P(M=0) equals the
// m-th elementary symmetric sum of the odds. The shared factor cancels.
// With at most 340 games and m <= 18, clipped odds keep sums finite.
function countOdds(logits,max=18){
  const dp=Array(max+1).fill(0);
  dp[0]=1;
  for(const z of logits){
    const p=clip(1/(1+exp(clip(-z,-700,700))),1e-12,1-1e-12);
    const odds=p/(1-p);
    for(let j=max;j>=1;j--)dp[j]+=odds*dp[j-1];
  }
  return dp;
}
function posterior(drift,n,countLogits){
  let q={};
  for(const [kind,a] of Object.entries(model.stats)){
    const p=a.weight*exp(-.5*((drift-a.mu)/a.sd)**2)/a.sd;
    const feasible=support[kind].filter(m=>m<=n);
    for(const m of feasible)q[m]=(q[m]||0)+p/feasible.length;
  }
  const normalizer=sum(Object.values(q));
  if(!normalizer)q={0:1};else for(const m in q)q[m]/=normalizer;
  const counts=countOdds(countLogits);
  const weights=Object.entries(q).map(([m,p])=>[m,p*Math.pow(counts[+m],model.power)]);
  const total=sum(weights.map(x=>x[1]));
  return Object.fromEntries(weights.map(([m,p])=>[m,p/total]));
}
const discounts=Array.from({length:10},(_,i)=>1/Math.log2(i+2)),ideal=[0];
for(const w of discounts)ideal.push(ideal.at(-1)+w);
// Bounded empirical log-odds permit ordinary elementary symmetric sums.
function utility(logits,q){
  const n=logits.length,K=Math.min(10,n),M=Math.max(...Object.keys(q).map(Number));
  const odds=logits.map(v=>exp(v-(logits[0]||0)));
  const suffix=Array.from({length:n+1},()=>Array(M+1).fill(0));
  suffix[n][0]=1;
  for(let i=n-1;i>=0;i--){
    suffix[i][0]=1;
    for(let j=1;j<=Math.min(M,n-i);j++)
      suffix[i][j]=suffix[i+1][j]+odds[i]*suffix[i+1][j-1];
  }
  const masses=Object.entries(q).filter(([m])=>+m>0).map(([m,p])=>[+m,p/suffix[0][+m]]);
  let states=[[0,0,1]],values=[];
  for(let k=0;k<=K;k++){
    let value=k===0?5*(q[0]||0):0;
    if(k>0)for(const [hits,gain,weight] of states){
      if(!hits)continue;
      for(const [m,p] of masses){
        if(m<hits||m-hits>n-k)continue;
        const score=gain/ideal[Math.max(k,Math.min(m,10))];
        const u=2*(+(score>=.2-1e-12)+ +(score>=.4-1e-12)+ +(score>=.6-1e-12));
        if(u)value+=p*u*weight*suffix[k][m-hits];
      }
    }
    values.push(value);
    if(k<K)states=states.flatMap(([h,g,w])=>[[h,g,w],[h+1,g+discounts[k],w*odds[k]]]);
  }
  return values;
}
function predict(snapshot){
  const games=snapshot.games.filter(g=>g.visits<25000);
  if(games.length<=3)return {ranked:[...games].sort((a,b)=>b.visits-a.visits||a.id.localeCompare(b.id)).map(g=>g.id)};
  const established=snapshot.games.filter(g=>g.visits>=25000&&g.days_since_release>=14);
  const drift=median((established.length?established:snapshot.games.filter(g=>g.days_since_release>=14)).map(g=>slope(g.daily_visits)));
  const X=games.map(g=>features(g,drift));
  const countLogits=X.map(x=>dot(model.countWeights,x)-log(model.pos));
  const logits=X.map((x,i)=>{
    const threshold=lg(100000-games[i].visits)-log(30)-x[0]-dot(model.outcomeWeights,x);
    return residualLogOdds(games[i].days_since_release,threshold);
  });
  const order=games.map((_,i)=>i).sort((i,j)=>logits[j]-logits[i]||games[i].id.localeCompare(games[j].id));
  const u=utility(order.map(i=>logits[i]),posterior(drift,games.length,countLogits));
  return {ranked:order.slice(0,u.indexOf(Math.max(...u))).map(i=>games[i].id)};
}
module.exports={predict,features,utility,countOdds,posterior};
if(require.main===module){
  const input=process.env.MAKEFUN_INPUT_DIR||'/input';
  const output=process.env.MAKEFUN_OUTPUT_DIR||'/output';
  fs.mkdirSync(output,{recursive:true});
  for(const name of fs.readdirSync(input).filter(n=>n.endsWith('.in')).sort()){
    const snapshot=JSON.parse(fs.readFileSync(path.join(input,name),'utf8'));
    fs.writeFileSync(path.join(output,name.slice(0,-3)+'.out'),JSON.stringify(predict(snapshot))+'\n');
  }
}
