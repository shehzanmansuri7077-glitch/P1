// Offline unit checks for the current local UI's pure decision and tracking functions.
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const script = name => fs.readFileSync(path.join(__dirname,'..','app',name),'utf8').split('<script>')[1].split('</script>')[0];
const main = script('index.html'), single = script('portrait.html');
for (const code of [main,single]) new vm.Script(code);
const {route,VisitBook,ageText,validate} = vm.runInNewContext(main.split('const player=')[0]+';({route,VisitBook,ageText,validate})');
const one = vm.runInNewContext(single.slice(single.indexOf('function route('),single.indexOf('function hairCheck('))+';route');
for(const decision of [one,route]){
  for(const [age,label] of [[19.99,1],[20,0],[24,0],[30,0],[30.01,1],[60,1]])
    assert.equal(decision(age,1,'Short').label,label);
  assert.equal(decision(22,0,'Long').label,1);
  assert.equal(decision(22,0,'Unclear').label,null);
}
const book = new VisitBook();
const people = [{box:[20,30,88],age:24,label:1},{box:[212,40,96],age:68.5,label:1}];
validate(people,400,240);
book.observe(people,0);
assert.equal(book.rows.length,0);
const here=book.observe(people,250);
assert.equal(JSON.stringify(book.rows),JSON.stringify([[1,250,24,1],[2,250,68.5,1]]));
assert.equal(route(here[0].age,here[0].label,'Short').label,0);
book.observe(people.slice().reverse(),500);
assert.equal(book.rows.length,2);
assert.equal(book.rows.filter(row=>row[2]>60).length,1);
assert.throws(()=>book.observe(people,2501),/gap/);
assert.equal(book.rows.length,2);
assert.equal(ageText(60.0001),'>60');
assert.equal(ageText(30.0001),'>30');
assert.equal(ageText(19.9999),'<20');
console.log('PASS both Task 1 views, original visit label, two-person tracking, gap protection and cutoff displays');
