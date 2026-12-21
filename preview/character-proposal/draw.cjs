// Original SVG pixel portraits. Run with Node and librsvg (rsvg-convert).
const fs=require('fs'), {execFileSync:run}=require('child_process')
process.chdir(__dirname)
const colors={navy:'10273C', ink:'182C3D', sky:'4DA8FF',jade:'2DD4BF',coral:'FF7A33',sun:'FFC233',rose:'F77FB4',iris:'B197FC',lime:'9BD63F',plum:'7A5C9E',slate:'9AA8BC',paper:'FFFDF6',white:'FFFFFF'}
const skins=[['FFE2CA','F7BE9B','C77B67'],['FFD49B','E9A36B','B86A4F'],['F8B38E','D98460','984C41'],['E49F73','BE7050','854037'],['B97555','904B39','642F2B'],['90543D','663328','492329']]
const hair=[['1A2034','303347','4B5164'],['3B2332','653938','9A5940'],['773935','B85E33','F69848'],['423845','6D6066','AB9390'],['60687F','A5B1C2','E5ECF2'],['9796A4','E3DBCD','FFFAEA']]
const clothes={sky:['195997','A1D6FF'],coral:['AB431D','FFB78C'],iris:['614894','D5BEFF'],jade:['006E70','9BFFEA'],rose:['9A396F','FFDAE8'],sun:['AD5919','FFE799'],lime:['4E7A1C','D9F5A8']}
// [id, name, cut, outfit, skin, hair, clothing, chapter, paper year, topic]
const cast=[
 ['frank','Frank Rosenblatt','Side part','Suit & tie',0,1,'sky','03','1958','The perceptron'],
 ['karen','Karen Spärck Jones','Silver waves','Scarf',0,5,'coral','04','1972','Term specificity'],
 ['geoffrey','Geoffrey Hinton','Swept back','Open collar',0,4,'iris','06','1986','Backpropagation'],
 ['fei','Fei-Fei Li','Long layers','Blazer',1,0,'jade','07','2015','ImageNet challenge'],
 ['mina','Mina','Twin puffs','Hoodie',4,0,'rose'],
 ['leo','Leo','Loose curls','Crew neck',2,1,'sun'],
 ['john','John Hopfield','Receding wisps','Suit & tie',0,5,'coral','05','1982','Associative memory'],
 ['jeffrey','Jeffrey Elman','Receding swept','Open collar shirt',0,5,'sky','08','1990','Simple recurrent network'],
 ['sepp','Sepp Hochreiter','Full short crop','Sweater over collar',0,4,'sky','10','1997','Long short-term memory'],
 ['yoshua','Yoshua Bengio','Short waves','Crew neck',0,4,'sky','11','2003','Neural language model'],
 ['kaiming','Kaiming He','Side fringe','Open collar shirt',1,0,'sky','13','2016','Residual networks'],
 ['diederik','Diederik Kingma','Side part','Crew neck',0,1,'lime','14','2013','Variational autoencoder'],
 ['ian','Ian Goodfellow','Short crop','Zip jacket',0,0,'lime','15','2014','Generative adversarial nets'],
 ['jascha','Jascha Sohl-Dickstein','Side part','Shirt & tie',0,1,'lime','16','2015','Diffusion models'],
 ['dzmitry','Dzmitry Bahdanau','Short crop','Open collar shirt',0,1,'iris','17','2014','Attention for translation'],
 ['ashish','Ashish Vaswani','Tied back','Open collar shirt',3,0,'iris','21','2017','The Transformer'],
 ['paul','Paul Christiano','Receding crop','Open collar shirt',0,3,'rose','27','2017','Learning from preferences'],
 ['albert','Albert Gu','Swept up','Blazer',1,0,'rose','28','2024','Selective state spaces'],
 ['david','David Silver','Receding crop','Crew neck',0,3,'rose','30','2016','AlphaGo'],
 ['keyulu','Keyulu Xu','Swept fringe','Crew neck',0,0,'iris','20','2019','Graph isomorphism network'],
 ['mathilde','Mathilde Caron','Shoulder length (placeholder)','Crew neck',0,1,'sun','22','2021','Self-distillation (DINO)']]
// Per-portrait drawing choices. Every part is one named variant, so a new portrait is data, not a new branch.
const looks={
 frank:{garment:'suit',tie:'coral',pocket:true,eyes:'open',glasses:'square',browbar:true,lift:true,mouth:'smile',hair:'sidepart'},
 karen:{garment:'scarf',eyes:'open',glasses:'round',mouth:'grin',earrings:true,hair:'locks'},
 geoffrey:{garment:'collar',eyes:'open',glasses:'square',mouth:'smile',lines:true,hair:'swept'},
 fei:{back:'long',garment:'suit',pendant:true,eyes:'closed',mouth:'grin',hair:'long'},
 mina:{back:'puffs',garment:'hoodie',eyes:'open',mouth:'o',earrings:true,hair:'curls'},
 leo:{garment:'stripe',eyes:'open',glasses:'round',mouth:'grin',hair:'curls'},
 john:{garment:'suit',tie:'sun',pocket:true,eyes:'open',mouth:'smile',lines:true,hair:'wisps'},
 jeffrey:{garment:'shirt',eyes:'open',mouth:'smile',hair:'receding'},
 sepp:{garment:'collar',eyes:'open',glasses:'round',mouth:'smile',hair:'full'},
 yoshua:{garment:'crew',eyes:'open',mouth:'grin',beard:'full',lines:true,hair:'wavy'},
 kaiming:{garment:'shirt',eyes:'open',glasses:'square',mouth:'grin',hair:'fringe'},
 diederik:{garment:'crew',eyes:'open',mouth:'grin',beard:'short',hair:'part'},
 ian:{garment:'zip',eyes:'open',glasses:'square',mouth:'smile',hair:'crop'},
 jascha:{garment:'shirt',tie:'sun',eyes:'open',mouth:'grin',hair:'part'},
 dzmitry:{garment:'shirt',eyes:'open',mouth:'smile',hair:'crop'},
 ashish:{garment:'shirt',eyes:'open',mouth:'grin',hair:'tied'},
 paul:{garment:'shirt',eyes:'open',mouth:'smile',beard:'short',hair:'receded'},
 albert:{garment:'suit',eyes:'open',glasses:'square',mouth:'smile',hair:'up'},
 david:{garment:'crew',eyes:'open',mouth:'smile',hair:'receded'},
 keyulu:{garment:'crew',eyes:'open',mouth:'smile',hair:'sweep'},
 // Placeholder: no public photo was found, so nothing distinctive is drawn.
 mathilde:{back:'shoulder',garment:'crew',eyes:'open',mouth:'smile',hair:'shoulder'}}
const write=(f,s)=>fs.writeFileSync(f,s)
const color=c=>'#'+(colors[c]||c)
const rect=(x,y,w,h,c)=>'<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+color(c)+'"/>'
const group=(x,y,z,b)=>'<g transform="translate('+x+' '+y+') scale('+z+')" shape-rendering="crispEdges">'+b+'</g>'
const svg=(w,h,b,title)=>'<svg xmlns="http://www.w3.org/2000/svg" width="'+w+'" height="'+h+'" viewBox="0 0 '+w+' '+h+'"><title>'+title+'</title>'+b+'</svg>'
function exportArt(name,w,h,b,title,scale=1){
 write(name+'.svg',svg(w,h,b,title))
 run('rsvg-convert',['-w',String(w*scale),'-o',name+'.png',name+'.svg'])
}
const N='navy', W='white'
function avatar(i){
 const [id,name,style,outfit,s,h,c]=cast[i], [L,M,D]=skins[s], [A,B,C]=hair[h], [S,H]=clothes[c], k=looks[id]
 let b='',layers={}
 function r(x,y,w,h,k){b+=rect(x,y,w,h,k)}
 function save(k){layers[k]='<g id="'+id+'-'+k+'">'+b+'</g>';b=''}
 function rows(x,y,ls,k){ls.forEach(([a,w,t=1])=>{r(x+a,y,w,t,k);y+=t})}
 function o(x,y,w,h,k,d=2){r(x+d,y,w-2*d,h,k);r(x,y+d,w,h-2*d,k);if(d>1)r(x+1,y+1,w-2,h-2,k)}
 // Short-hair crown shared by the newer portraits: outline, fill, temples down to the ears.
 function crown(){
  rows(0,3,[[13,14],[10,20],[8,24],[7,26,2],[6,28,2]],N)
  rows(0,4,[[11,18],[9,22],[8,24,2],[7,26,2]],A)
  r(6,10,1,6,N);r(33,10,1,6,N);r(7,10,3,6,A);r(30,10,3,6,A)
 }
 // Back of hair and silhouette
 if(k.back==='long'){o(5,5,30,35,N,5);o(6,6,28,32,A,4);r(7,18,3,15,B);r(30,17,2,15,B)}
 if(k.back==='puffs') for(const x of [0,25]){o(x,2,15,14,N,4);o(x+1,3,13,12,A,3);o(x+2,4,5,4,B,1);r(x+5,3,4,2,C);r(x+8,10,4,3,B)}
 if(k.back==='shoulder'){o(5,6,30,27,N,4);o(6,7,28,25,A,3)}
 if(k.hair==='tied'){o(15,0,10,5,N,1);o(16,1,8,3,A,1);r(18,1,4,1,B)}
 save('back')
 // Garments
 rows(0,30,[[14,12,2],[10,20],[7,26],[5,30],[4,32,2],[3,34,3],[2,36,4]],N)
 rows(0,32,[[13,14],[10,20],[7,26],[6,28],[5,30,3],[4,32,4]],S)
 rows(0,33,[[12,16],[9,22],[7,26],[6,28,3],[5,30,4]],c)
 r(4,42,32,1,S);r(8,39,1,4,S);r(31,39,1,4,S);r(8,36,5,1,H);r(6,37,3,1,H)
 const g=k.garment
 if(g==='suit'){
  rows(0,33,[[11,18],[12,16],[13,14],[14,12],[15,10],[16,8],[17,6],[18,4,3]],W)
  for(let j=0;j<6;j++){r(10+j,34+j,3,1,S);r(27-j,34+j,3,1,S)}
  r(10,36,3,1,H);r(27,36,3,1,H)
  if(k.tie){r(18,36,4,2,N);r(19,38,2,2,N);r(18,40,4,3,N);r(19,37,2,1,k.tie);r(19,40,1,3,k.tie);if(k.pocket)r(26,39,4,1,W)}
  else if(k.pendant){r(17,38,6,5,N);r(16,37,8,3,N);r(19,39,2,2,'sun')}
 }else if(g==='scarf'){
  for(let j=0;j<5;j++){r(11+j*2,33+j,5,2,'sun');r(25-2*j,33+j,4,2,'rose')}
  r(16,37,8,2,'plum');r(21,39,3,4,'sun');r(17,39,3,3,'rose')
 }else if(g==='collar'){
  r(16,34,8,5,W);r(18,38,4,5,S);r(20,39,1,4,H)
  for(let j=0;j<5;j++){r(12+j,33+j,3,1,H);r(25-j,33+j,3,1,H)}
  r(21,40,1,1,W)
 }else if(g==='hoodie'){
  o(6,31,28,7,S);o(8,32,24,5,c);r(10,35,20,2,H);r(14,37,2,5,W);r(24,37,2,5,W)
 }else if(g==='stripe'){r(13,33,14,3,S);r(16,36,8,1,S);r(8,39,24,2,N);r(9,39,22,1,'jade')}
 else if(g==='shirt'){
  if(k.tie){r(16,33,8,3,H);r(18,36,4,2,N);r(19,38,2,2,N);r(18,40,4,3,N);r(19,37,2,1,k.tie);r(19,40,1,3,k.tie)}
  else{rows(0,33,[[16,8],[17,6],[18,4]],M);r(19,36,2,1,M);r(20,37,1,6,S);r(20,39,1,1,H)}
  for(let j=0;j<5;j++){r(12+j,33+j,3,1,H);r(25-j,33+j,3,1,H)}
  for(let j=0;j<4;j++){r(13+j,33+j,1,1,S);r(26-j,33+j,1,1,S)}
 }else if(g==='crew'||g==='zip'){
  r(13,33,14,3,S);r(16,36,8,1,S)
  if(g==='zip'){r(20,37,1,6,N);r(19,37,1,1,H);r(21,37,1,1,H)}
 }
 save('clothes')
 r(15,27,10,7,N);r(16,27,8,7,D);r(17,32,6,3,M)
 for(const x of [5,30]){o(x,16,5,8,N,1);o(x+1,17,3,6,M,1);r(x+2,19,1,2,D)}
 rows(0,6,[[12,16],[9,22,2],[8,24,9],[7,26,4],[8,24,3],[9,22,2],[11,18,2],[13,14],[15,10,2]],N)
 rows(0,7,[[12,16],[10,20,2],[9,22,10],[8,24,2],[9,22,3],[10,20,2],[12,16,2],[14,12],[16,8]],D)
 rows(0,9,[[10,20,11],[9,22,3],[10,20,2],[12,16,2],[14,12,2],[16,8]],M)
 rows(0,10,[[10,16],[10,19,10],[11,17,4],[12,15,2],[14,12,2],[16,8]],L)
 r(11,21,3,1,M);r(25,21,3,1,M)
 r(20,18,1,3,M);r(19,21,3,1,D)
 save('face')
 // Brows, eyes, mouth and glasses
 for(const x of [12,23]){
  r(x,14,5,1,A);r(x+(x===12?0:4),15,1,1,A)
  if(k.eyes==='closed'){r(x,18,5,1,N);r(x+1,17,3,1,N);r(x+2,18,2,2,N)}
  else{r(x+1,17,4,3,W);r(x+2,17,2,3,N);r(x+3,17,1,1,W)}
 }
 if(k.lift){r(13,13,4,1,A);r(23,13,4,1,A)}
 save('expression')
 if(k.glasses){
  for(const x of [9,21]){
   r(x,16,10,1,N);r(x,17,1,4,N);r(x+9,17,1,4,N)
   if(k.glasses==='round'){r(x+1,21,1,1,N);r(x+8,21,1,1,N);r(x+2,22,6,1,N)}
   else r(x+1,21,8,1,N)
   r(x+1,17,1,2,W);r(x+2,17,1,1,W)
  }
  r(18,17,4,1,N);r(8,16,2,2,N);r(30,16,2,2,N)
  if(k.browbar){r(9,15,10,1,N);r(21,15,10,1,N)}
 }
 save('glasses')
 // Beards sit under the mouth: sideburns, cheeks, chin and moustache.
 if(k.beard){
  const full=k.beard==='full'
  r(8,18,2,5,B);r(30,18,2,5,B)
  rows(0,22,full?[[8,24,3],[9,22,2],[11,18,2],[13,14],[15,10]]:[[8,3,2],[9,3],[10,20,2],[12,16,2],[14,12],[16,8]],B)
  if(!full){r(29,22,3,2,B);r(28,24,3,1,B)}
  rows(0,full?28:27,[[12,16],[14,12],[16,8]].slice(full?0:1),A)
  r(15,22,10,1,full?B:A);r(14,23,2,1,B);r(24,23,2,1,B)
  if(full){r(10,24,1,2,C);r(29,24,1,2,C);r(19,29,2,1,C)}
 }
 if(k.mouth==='o'){o(18,24,4,3,N,1);r(18,11,1,1,M);r(13,13,4,1,N);r(12,14,5,1,L)}
 else if(k.mouth==='grin'){r(15,24,10,1,N);r(16,25,8,1,W);r(17,26,6,1,N);r(16,26,1,1,N);r(23,26,1,1,N)}
 else{r(16,24,8,1,N);r(15,23,1,1,N);r(24,23,1,1,N);if(!k.beard)r(18,26,4,1,M)}
 if(id==='geoffrey'){r(15,23,1,1,L);r(24,23,1,1,L);r(16,24,1,1,L);r(23,24,1,1,L);r(18,27,5,1,M);r(10,22,2,1,D);r(28,22,2,1,D);r(16,12,8,1,M);r(17,10,6,1,M)}
 else if(k.lines){r(10,22,2,1,D);r(28,22,2,1,D)}
 if(k.earrings){r(6,22,2,3,'sun');r(32,22,2,3,'sun')}
 save('features')
 // Hair crowns and characteristic locks
 const hs=k.hair
 if(hs==='sidepart'){
  rows(0,2,[[13,11],[10,17],[8,21],[7,24,2],[6,27,4],[7,4,6]],N)
  rows(0,3,[[13,10],[10,16],[9,19],[8,22,2],[7,25,3]],A)
  r(9,6,13,3,B);r(12,5,10,1,C);r(10,7,7,1,C)
  r(25,7,5,3,B);r(24,6,1,4,M);r(23,8,1,2,M)
  r(9,10,10,1,A);r(10,11,5,1,A);r(29,10,4,6,N);r(29,10,2,4,B)
 }else if(hs==='locks'||hs==='curls'){
  const locks=hs==='locks'?[[6,8],[9,5],[12,3],[18,2],[24,4],[28,7],[29,10]]:[[6,8],[8,5],[12,3],[15,1],[20,2],[24,3],[27,6],[29,10]]
  for(const [x,y] of locks)o(x-1,y-1,9,8,N)
  for(const [x,y] of locks){o(x,y,7,6,B);r(x+1,y+1,4,2,C);r(x+2,y,3,1,C);r(x+2,y+5,3,1,A)}
  if(hs==='locks'){r(15,7,8,2,B);r(18,8,5,2,C);r(8,13,2,3,A);r(30,13,2,3,A)}
  else{for(const [x,y] of [[12,6],[18,5],[23,7]]){o(x,y,6,5,A,1);r(x+1,y,4,2,B)}}
 }else if(hs==='swept'){
  rows(0,1,[[17,10],[13,15],[10,21],[8,24,2],[7,26,3]],N)
  rows(0,2,[[17,9],[14,13],[11,18],[9,22,2],[8,24,2]],B)
  r(11,6,12,3,C);r(13,5,11,1,C);r(17,4,10,1,C);r(23,7,6,2,C)
  r(14,7,12,2,L);r(17,6,10,1,C);r(7,9,5,6,N);r(8,9,3,6,B);r(9,8,5,3,C);r(8,12,2,4,C)
  r(28,9,5,6,N);r(29,8,3,7,B);r(30,10,2,4,C);r(27,8,3,3,A)
 }else if(hs==='long'){
  rows(0,2,[[14,11],[11,18],[9,22],[8,24,3],[7,26,2]],N)
  rows(0,3,[[14,11],[11,17],[10,20],[9,22,2],[8,24,3]],A)
  r(7,10,4,20,A);r(29,10,4,24,A);r(11,10,8,1,A);r(10,11,6,1,A);r(10,12,4,1,A)
  r(24,9,2,1,A);r(25,10,5,1,A);r(27,11,3,1,A);r(28,12,2,2,A)
  r(9,9,3,3,B);r(12,7,6,2,B);r(16,5,7,2,B);r(12,8,4,1,C)
  r(8,13,2,14,B);r(30,15,1,12,C);r(9,27,2,8,A);r(10,32,2,4,A);r(28,24,2,11,A)
 }else if(hs==='wisps'||hs==='receding'){
  // Hair at the temples and above the ears; the crown shows skin.
  for(const x of [6,30]){r(x,8,4,9,N);r(x+(x===6?1:0),9,3,7,B);r(x+1,11,2,3,A)}
  if(hs==='wisps'){r(13,6,4,1,A);r(18,5,5,1,A);r(24,6,3,1,A);r(14,7,2,1,B);r(23,7,2,1,B)}
  else{
   rows(0,3,[[15,10],[12,16],[10,20,2]],N)
   rows(0,4,[[15,10],[12,16],[11,6],[23,6]],B)
   r(16,4,7,1,C);r(13,5,5,1,C);r(24,6,4,1,A);r(12,6,4,1,A);r(10,7,1,2,N);r(29,7,1,2,N)
  }
 }else if(hs==='full'){
  rows(0,1,[[13,6],[21,6],[11,18],[9,22],[8,24],[7,26,2],[6,28,3]],N)
  rows(0,2,[[14,4],[22,4],[11,18],[9,22],[8,24,2],[7,26,3]],B)
  r(6,10,1,6,N);r(33,10,1,6,N);r(7,10,3,6,B);r(30,10,3,6,B)
  r(12,3,6,1,C);r(10,4,6,1,C);r(22,3,5,1,C);r(23,4,5,1,C);r(9,6,5,1,C);r(25,6,5,1,C);r(15,7,9,1,C)
  r(8,9,3,1,A);r(29,9,3,1,A);r(13,9,14,1,A);r(7,12,2,3,A);r(31,12,2,3,A)
 }else if(hs==='wavy'){
  crown()
  for(const [x,y] of [[8,5],[11,3],[15,2],[20,2],[24,3],[27,5]]){o(x-1,y-1,7,5,N,1);o(x,y,5,3,B,1);r(x+1,y,3,1,C)}
  r(8,7,24,2,B);r(10,7,4,1,C);r(17,7,5,1,C);r(25,7,4,1,C);r(9,9,22,1,A)
  r(7,10,3,6,B);r(8,13,2,2,A);r(30,10,3,6,B);r(30,13,2,2,A)
 }else{
  crown()
  // Highlight strokes and hairline for each short style.
  if(hs==='crop'){r(10,5,6,1,B);r(9,6,9,1,B);r(22,6,7,1,B);r(12,5,3,1,C);r(23,7,5,1,B);r(12,10,4,1,A);r(25,10,3,1,A)}
  if(hs==='part'){r(14,4,1,3,B);r(15,5,12,1,B);r(16,6,11,1,C);r(9,6,5,1,B);r(9,10,7,1,A);r(10,11,4,1,A);r(26,8,4,1,B)}
  if(hs==='receded'){r(11,5,8,1,B);r(21,5,7,1,B);r(13,6,3,1,C);r(10,8,4,2,L);r(26,8,4,2,L);r(10,8,1,2,D);r(29,8,1,2,D);r(9,8,1,2,N);r(30,8,1,2,N)}
  if(hs==='fringe'){r(11,5,8,1,B);r(9,6,12,1,B);r(12,5,4,1,C);rows(0,10,[[9,14],[9,10],[9,6],[10,3]],A);r(15,9,4,1,B);r(11,10,4,1,B)}
  if(hs==='up'){rows(0,2,[[16,12],[14,16]],N);rows(0,3,[[17,10],[15,14]],A);r(15,4,13,1,B);r(18,3,8,1,C);r(17,5,10,1,C);r(10,6,6,1,B);r(23,8,6,1,B);r(11,10,3,1,A)}
  if(hs==='sweep'){r(11,5,8,1,B);r(9,6,12,1,B);r(13,5,4,1,C);rows(0,10,[[17,14],[21,10],[25,6],[27,4]],A);r(20,9,6,1,B);r(24,10,4,1,B);r(9,10,3,1,A)}
  if(hs==='shoulder'){r(14,4,1,3,B);r(15,5,12,1,B);r(16,6,10,1,C);r(9,6,5,1,B);r(9,10,6,1,A);r(25,10,6,1,A);r(7,10,3,16,A);r(30,10,3,16,A);r(8,12,1,12,B);r(31,12,1,12,B)}
  if(hs==='tied'){r(9,6,22,1,B);r(11,5,18,1,C);r(13,8,14,1,B);r(18,4,4,1,A)}
 }
 save('hair')
 return layers
}
const art=cast.map((row,i)=>avatar(i))
const face=i=>Object.values(art[i]).join('')
for(const [i,row] of cast.entries()) exportArt(row[0],40,44,group(0,0,1,face(i)),row[1],24)
exportArt('lineup',240,44,cast.slice(0,6).map((row,i)=>group(i*40,0,1,face(i))).join(''),'Pilot portraits',5)
function label(x,y,s,size=32,bold=false,align='start',fill=N){
 return '<text x="'+x+'" y="'+y+'" text-anchor="'+align+'" fill="'+color(fill)+'" font-family="Arial, sans-serif" font-size="'+size+'" font-weight="'+(bold?700:400)+'">'+s.replaceAll('&','&amp;')+'</text>'
}
function frame(x,y,w,h,r,c){
 return rect(x+r,y,w-2*r,h,c)+rect(x,y+r,w,h-2*r,c)+rect(x+r/2,y+r/2,w-r,h-r,c)
}
function bubble(kind){
 const thought=kind==='thought'
 let a=frame(0,0,120,35,thought?9:4,N)+frame(1,1,118,33,thought?9:4,thought?'FFF3C7':W)
 if(thought){
  for(const [x,y,d] of [[17,34,7],[10,40,5],[5,44,3]]){
   a+=frame(x,y,d,d,1,N)+rect(x+1,y+1,d-2,d-2,'FFF3C7')
  }
 }else{
  for(let i=0;i<11;i++)a+=rect(14-i,34+i,13-i,1,N)
  for(let i=0;i<10;i++)a+=rect(15-i,34+i,10-i,1,W)
 }
 return a
}
for(const k of ['speech','thought'])for(const d of ['left','right']){
 const b=group(0,0,1,bubble(k))
 exportArt(k+'-'+d,120,48,d==='left'?b:'<g transform="translate(120 0) scale(-1 1)">'+b+'</g>',k+' '+d,16)
}
const ribbon=['sky','jade','sun','coral','rose','iris']
function page(n,title){
 let b=rect(0,0,1920,1080,'FBFAF6')
 b+=label(80,69,'A HISTORY OF NEURAL NETWORKS     /     CHARACTER STUDY     '+n,24,true,'start','006E70')
 b+=label(78,157,title,75,true)
 ribbon.forEach((c,i)=>{b+=rect(1456+i*64,84,64,24,c)+rect(1456+i*64,108,24,24,c)})
 return b
}
let b=page('01','The people behind the ideas')
for(let i=0;i<4;i++){
 const x=80+i*448, a=cast[i]
 b+=frame(x,211,416,310,24,['DCEEFF','FFE5D4','EBE4FF','CDF7EF'][i])
 b+=group(x+88,256,6,face(i))
 b+=rect(x,514,416,9,a[6])
 b+=label(x+208,579,a[1],36,true,'middle')
 b+=label(x+208,624,a[9],30,false,'middle')
 b+=label(x+208,664,'CH. '+a[7]+'    /    '+a[8]+' PAPER',21,true,'middle','475A70')
}
b+=rect(80,708,1760,3,'BCD2DA')
b+=label(80,765,'IN THE MARGIN     /     TWO FICTIONAL READERS TRY THE SEARCH EXAMPLE',23,true,'start','006E70')
b+=group(80,818,4,face(4))+group(1680,818,4,face(5))
b+=group(245,793,5.4,bubble('thought'))
b+='<g transform="translate(1675 793) scale(-5.4 5.4)" shape-rendering="crispEdges">'+bubble('speech')+'</g>'
b+=label(569,872,'Every report says “log.”',35,true,'middle')+label(569,923,'Does that help me rank them?',34,false,'middle')
b+=label(1351,872,'Cover “log” in every report.',35,true,'middle')+label(1351,923,'Which report wins now?',34,false,'middle')
b+=label(160,1035,'Mina',25,true,'middle')+label(1760,1035,'Leo',25,true,'middle')
exportArt('cast',1920,1080,b,'The people behind the ideas')
b=page('02','One palette for print and video')
const head=(x,y,t)=>label(x,y,t,25,true,'start','006E70')
b+=head(80,233,'01    HAIR STYLES')+head(80,473,'02    CLOTHING')
for(let i=0;i<6;i++){
 const x=80+i*297, a=cast[i], center=x+137
 b+=frame(x,255,275,141,14,'EBEFF3')+(i===3?group(center-60,258,3,art[i].hair):group(center-100,267,5,art[i].back+art[i].hair))
 b+=label(center,432,a[2],26,true,'middle')
 b+=frame(x,491,275,114,14,'EBEFF3')+group(center-120,325,6,art[i].clothes)
 b+=label(center,643,a[3],26,true,'middle')
}
b+=head(80,715,'03    SKIN TONES     /     LIGHT, MIDTONE, SHADE')+head(982,715,'04    HAIR COLORS')
for(let j=0;j<2;j++)for(let i=0;i<6;i++){
 const x=80+j*902+i*147, sw=[skins,hair][j][i]
 for(let k=0;k<3;k++)b+=rect(x+44*k,739,44,58,sw[k])
 b+=label(x+66,830,(j?'H':'S')+'0'+(i+1),23,true,'middle')
}
b+=head(80,898,'05    BOOK COLORS     /     NAVY OUTLINES & BRIGHT ACCENTS')
;[N,'sky','jade','sun','coral','rose','iris','lime','plum','slate'].forEach((c,i)=>{
 const x=80+i*177
 b+=rect(x,921,163,48,c)+label(x+80,1012,color(c),24,true,'middle')
})
exportArt('palette',1920,1080,b,'Palette and interchangeable parts')
const meta={canvas:[40,44],name:'Researcher portraits',colors,bubbleFills:{thought:"FFF3C7",speech:"FFFFFF"},skinLightMidShadow:skins,hairShadowMidLight:hair,clothingShadowLight:clothes,cast:cast.map(([id,name,cut,outfit,s,h,c,ch,date,work])=>({id,name,cut,outfit,skin:'S0'+(s+1),hair:'H0'+(h+1),clothing:c,chapter:ch,paperYear:date,topic:work,kind:ch?'researcher':'fictional reader'}))}
write('palette.json',JSON.stringify(meta,null,2)+'\n')
write('palette.hex',[...new Set([...Object.values(colors),...skins.flat(),...hair.flat(),...Object.values(clothes).flat(),'FFF3C7'])].join('\n')+'\n')
b=page('03','A question worth stopping for')
b+=frame(80,207,1760,252,24,'FFE6CB')+group(106,219,5,face(1))
b+=label(355,278,'HISTORY    /    KAREN SPÄRCK JONES    /    1972',26,true,'start','843712')
b+=label(355,347,'A word that appears in few reports can help you narrow a search.',40,true)
b+=label(355,407,'Spärck Jones used the number of documents containing a word to measure how specific it was.',32)
b+=head(80,535,'TRY IT     /     WHICH REPORT MENTIONS “DISK” MOST OFTEN?')
const docs=[['log','disk','disk'],['log','disk','cache'],['log','cache','tape'],['log','tape','tape']]
docs.forEach((words,i)=>{
 const y=576+i*93
 b+=label(80,y+47,'0'+(i+1),30,true)
 words.forEach((w,j)=>{
 const x=160+j*214
 b+=frame(x,y,198,68,10,w==='disk'?'sky':w==='log'?'FFE997':'E6EBF1')+label(x+99,y+45,w,32,true,'middle')
 })
})
b+=group(898,505,4,face(4))+group(1079,482,6,bubble('thought'))
b+=label(1439,568,'Every report contains “log.”',35,true,'middle')+label(1439,624,'Should I count it?',35,false,'middle')
b+=group(898,803,4,face(5))+group(1079,777,6,bubble('speech'))
b+=label(1439,866,'Hide the first column.',35,true,'middle')+label(1439,922,'Did the winner change?',35,false,'middle')
b+=label(80,1024,'Source    Spärck Jones (1972)    /    doi.org/10.1108/eb026526',23,false,'start','475A70')
exportArt('example',1920,1080,b,'Term specificity in four sample reports')
fs.mkdirSync('parts',{recursive:true})
for(const [i,row] of cast.entries()){
 const {back,hair,clothes,glasses}=art[i]
 for(const [key,value] of Object.entries({hair,back,clothes,glasses})){
  if(value.includes('<rect'))exportArt('parts/'+row[0]+'-'+key,40,44,group(0,0,1,value),row[1]+' '+key,24)
 }
}
