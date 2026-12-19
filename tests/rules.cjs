// Offline checks for the shared rules and both viewers, using invented data only.
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const script = name => fs.readFileSync(path.join(__dirname,'..','app',name),'utf8').split('<script>')[1].split('</script>')[0];
const main = script('index.html'), single = script('portrait.html');
const shared = main.slice(main.indexOf('// Begin shared tracking'), main.indexOf('// End shared tracking'));
new vm.Script(main);
new vm.Script(single.replace('// __P1_TRACKING__', shared));
const {route,VisitBook,ageText,validate,frameCues,inspectHair} = vm.runInNewContext(
  main.split('const player=')[0]+';({route,VisitBook,ageText,validate,frameCues,inspectHair})');
const face = (x=40,age=24,label=1,hair='Short',extra={})=>({box:[x,35,80],age,label,hair,...extra});
const repeat = (book,people,n,start=0) => {
  let here;
  for(let i=0;i<n;i++)here=book.observe(people,start+i*250);
  return here
};
const fromVM=x=>JSON.parse(JSON.stringify(x));
for(const [age,label] of [[19.99,1],[20,0],[24,0],[30,0],[30.01,1],[60,1]])
  assert.equal(route(age,1,'Short').label,label);
assert.equal(route(22,0,'Long').label,1);
assert.equal(route(22,0,'Unclear').label,null);
assert.equal(route(NaN,0,'Short').label,null);
assert.equal(ageText(60.0001),'>60');
assert.equal(ageText(30.0001),'>30');
assert.equal(ageText(19.9999),'<20');
assert.throws(()=>validate([face(0,NaN)],400,240),/data/);
assert.throws(()=>validate([face(321)],400,240),/data/);
assert.throws(()=>validate(Array(9).fill(face()),400,240),/data/);

const ages=[12,24.6,24.1,26,75,63,15,80,21];
let b=new VisitBook();
for(const [i,a] of ages.entries()){
  const [p]=b.observe([face(40+i%2*4,a,i<5?1:0,i<5?'Short':'Long')],i*250);
  if(i<4)assert.equal(p.locked,false);
  else{
    assert.equal(p.locked,true);
    assert.equal(p.age,24.6);
    assert.equal(p.label,1);
    assert.equal(p.hair,'Short');
    assert.equal(route(p.age,p.label,p.hair).label,0);
    assert.ok(p.box[0]>40&&p.box[0]<44)
  }
}
assert.deepEqual(fromVM(b.rows),[[1,250,24.6,1]]);
assert.ok(b.review.has(1));
assert.throws(()=>b.observe([],2000),/time/);
assert.throws(()=>b.observe([],7001),/gap/);

b=new VisitBook();
repeat(b,[face(10,60),face(210,60.001),face(410,29,0,'Long')],5);
assert.equal(b.rows.filter(r=>r[2]>60).length,1);
assert.deepEqual(fromVM(b.rows[2]),[3,250,29,0]);
b.excluded.add(2);
assert.equal(b.included().length,2);
b.excluded.clear();
assert.equal(b.included().length,3);

// Alternate direction and detector order. The centre face disappears for 1 to 4.75 s.
for(let hidden=4;hidden<=19;hidden++){
  b=new VisitBook();
  const group=[face(20),face(220,65),face(420,42)];
  repeat(b,group,5);
  repeat(b,[group[2],group[0]],hidden,1250);
  assert.deepEqual(fromVM(b.held()),[2]);
  const back=repeat(b,[group[2],face(242,27,0),group[0]],6,1250+hidden*250);
  assert.deepEqual(fromVM(back.map(p=>p.id)),[1,2,3]);
  assert.equal(back[1].age,65);
  assert.equal(b.rows.length,3);
  assert.equal(b.held().length,0)
}
b=new VisitBook();
repeat(b,[face()],5);
repeat(b,[],20,1250);
repeat(b,[face()],5,6250);
assert.equal(b.rows.length,2,'Long absences must permit a new visit');

const red=[200,20,30,201,20,30,199,20,30],blue=[20,20,199,20,20,202,20,20,200];
b=new VisitBook();
for(let i=0;i<=14;i++){
  const a=face(10+20*i,25,1,'Long',{shirt:red});
  const z=face(300-20*i,68,0,'Short',{shirt:blue});
  const people=b.observe(i%2?[z,a]:[a,z],250*i);
  if(i>3)assert.deepEqual(fromVM(people.map(p=>p.age)),[25,68]);
  if(i===14)assert.ok(people[0].box[0]>people[1].box[0])
}
assert.equal(b.rows.length,2,'Crossing visitors keep distinct IDs');
b=new VisitBook();
repeat(b,[face(35,25,1,'Long',{shirt:red})],5);
repeat(b,[],6,1250);
repeat(b,[face(35,68,0,'Short',{shirt:blue})],5,2750);
assert.equal(b.rows.length,2,'A contrasting replacement after a gap needs a fresh reading');

// A patterned shoulder area moves over three box widths while the face is missing.
b=new VisitBook();
for(let i=0;i<25;i++){
  const x=20+Math.max(0,i-4)*13,w=520,h=220,data=new Uint8ClampedArray(w*h*4);
  for(let y=121;y<195;y++)for(let j=0;j<80;j++){
    const k=4*(y*w+x+j);
    data[k]=data[k+1]=data[k+2]=((j*29+y*13)%216)+35
  }
  const p=face(x);Object.assign(p,frameCues(data,w,h,p.box));
  b.observe(i<5||i>=19?[p]:[],250*i,null,{data,w,h})
}
assert.equal(b.rows.length,1,'Shoulder motion bridges a long turn');

b=new VisitBook();
b.observe([face()],0);
b.observe([],250);
b.finalize();
assert.equal(b.rows.length,0,'One detection is not a visit');
b=new VisitBook();
repeat(b,[face(10,60.2,0)],2);
b.finalize();b.finalize();
assert.equal(b.rows.length,1);
assert.ok(b.review.has(1));
b=new VisitBook();
b.observe([face(20,7,0,'Short',{quality:.1})],0);
repeat(b,[face(20,63.4,1,'Long')],5,250);
assert.equal(b.rows[0][2],63.4);
assert.equal(b.rows[0][3],1);
assert.equal(b.review.has(1),true);
b=new VisitBook();
for(let i=0;i<8;i++)b.observe([face(15,24,1,i%2?'Long':'Short')],i*250);
assert.equal(b.tracks[0].hair,null,'Split hair votes must remain inconclusive');
assert.equal(inspectHair(new Uint8Array(300*300*4),300,300,[80,60,100]).hair,'Unclear');
assert.equal(inspectHair(new Uint8Array(300*300*4),300,300,[0,0,90]).hair,'Unclear');
console.log('PASS age, hair, senior cutoff, locks, box smoothing, 16 gap lengths, crossing, replacement, moving shoulders, short visits and review');

b=new VisitBook();
repeat(b,[face(30,58.25,1)],5);
assert.equal(b.review.size,0);
const [same]=repeat(b,[face(30,63.5,0)],4,1250);
assert.equal(same.age,58.25);
assert.equal(same.label,1);
assert.equal(same.review,true);
assert.deepEqual(fromVM(b.rows),[[1,250,58.25,1]]);
assert.deepEqual(fromVM([...b.review]),[1]);
console.log('PASS later sustained cutoff disagreement flags the original locked visit');
