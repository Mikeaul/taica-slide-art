const ROOT = 'C:/Users/User/Desktop/Ntucool，期末專案';
const FONT = 'Microsoft JhengHei';
const C = {ink:'#152D45', muted:'#4D687C', blue:'#286FAE', teal:'#168B80', pale:'#EAF3FA', gray:'#E7EDF3', red:'#B54842', white:'#FFFFFF'};

function shape(slide, x,y,w,h,fill, geometry='rect') {
  return slide.shapes.add({geometry,position:{left:x,top:y,width:w,height:h},fill,line:{fill:'none',width:0}});
}
function text(slide,name,value,x,y,w,h,size='19pt',color=C.ink,bold=false) {
  const s=slide.shapes.add({name,geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
  s.text=value; s.text.style={fontFamily:FONT,fontSize:size,color,bold}; return s;
}
function img(slide,path,x,y,w,h,alt,crop) {
  const args={path:ROOT+'/'+path,position:{left:x,top:y,width:w,height:h},fit:'contain',alt};
  if(crop) args.crop=crop;
  return slide.images.add(args);
}
function base(presentation,title,subtitle,page,source) {
  const s=presentation.slides.add({width:1280,height:720}); s.background.fill='#FAFBFD';
  text(s,'Title',title,64,42,1148,60,'30pt',C.ink,true);
  if(subtitle) text(s,'Subtitle',subtitle,66,108,1146,45,'17pt',C.muted);
  text(s,'Source',source,66,676,1060,25,'10pt','#60778A');
  text(s,'Page',String(page).padStart(2,'0'),1170,674,55,25,'10pt','#60778A');
  return s;
}
function bullet(slide, value, x,y,w) {
  shape(slide,x,y+10,8,8,C.teal,'ellipse');
  text(slide,'Body',value,x+20,y,w-20,64,'19pt',C.ink);
}
function evidenceSlide(presentation, spec, page) {
  const s=base(presentation,spec.title,spec.subtitle,page,'資料來源　本機介面截圖與同次輸出 PNG');
  text(s,'Panel heading','介面條件',64,155,230,30,'15pt',C.blue,true);
  text(s,'Panel heading','結果與同次縮圖',322,155,235,30,'15pt',C.blue,true);
  text(s,'Panel heading','下載的原圖',610,155,560,30,'15pt',C.blue,true);
  img(s,spec.screen,64,190,230,342,'同次操作介面的上半段，含模式與提示詞',{left:0,top:0.02,right:0,bottom:0.68});
  img(s,spec.screen,322,188,228,444,'同次操作介面的下半段，含結果與縮圖',{left:0,top:0.53,right:0,bottom:0.04});
  img(s,spec.original,612,198,570,355,'與左側介面同一次生成的原始 PNG');
  text(s,'Body',spec.detail,612,574,560,50,'16pt',C.muted);
  return s;
}

export async function addBatch({presentation,input}) {
  for (const key of input.keys) {
    let s;
    if(key==='motivation') {
      s=base(presentation,'做簡報時，配圖也要替文字留位置','學生可以在自己的電腦上指定物件、顏色與構圖，直接產生配圖。',2,'資料來源　專案大綱設想');
      bullet(s,'做簡報時，橫式圖片要為標題留白。',72,200,590);
      bullet(s,'做海報時，同一個圖示要能放大。',72,287,590);
      bullet(s,'透明背景讓圖示能融入不同底色。',72,374,590);
      shape(s,747,185,405,250,'#EAF3FA');
      shape(s,783,218,332,186,C.white);
      shape(s,820,255,113,12,'#A9C6DC'); shape(s,820,285,140,8,'#D2E0EC'); shape(s,820,305,125,8,'#D2E0EC');
      img(s,'output/期末專案/素材/原圖_透明相機.png',947,235,150,150,'同次產生的透明相機圖示');
      text(s,'Caption','簡報版面示意',747,461,405,30,'15pt',C.muted);
    } else if(key==='models') {
      s=base(presentation,'三種模型分別生成圖示、物件與幾何背景','向量與擴散模型從隨機權重開始訓練，LoRA 則微調預訓練模型的風格。',3,'資料來源　專案訓練設定與模型紀錄');
      const xs=[75,420,770], widths=[300,300,410];
      ['模型','訓練方式','用途與限制'].forEach((v,i)=>text(s,'Panel heading',v,xs[i],174,widths[i],35,'17pt',C.blue,true));
      shape(s,75,217,1090,2,'#A9BFCE');
      const rows=[
        ['自製向量模型','600,272 個參數\n訓練 3,000 步','20 類扁平圖示\nSVG 與高解析 PNG'],
        ['自製擴散模型','文字條件 U-Net\n合計訓練 20,000 步','64 × 64 幾何背景與三種物件'],
        ['SD 1.5 + LoRA','81 張幾何背景\n微調 400 步','512 × 512 幾何風格比較']
      ];
      rows.forEach((row,r)=>{const y=241+r*120; row.forEach((v,i)=>text(s,'Body',v,xs[i],y,widths[i],92,'18pt',i===0?C.ink:C.muted,i===0)); if(r<2)shape(s,75,y+103,1090,1,C.gray);});
    } else if(key==='data') {
      s=base(presentation,'20 組繪圖程式產生 11,200 筆向量資料','每種物件都有一組繪圖程式。改變隨機種子，就能產生不同位置與大小的樣本。',4,'資料來源　vector_dataset_manifest.json 與資料驗證紀錄');
      img(s,'evidence/vector_dataset_contact_sheet.png',70,170,580,400,'原創訓練圖形樣本，並非模型生成結果');
      text(s,'Caption','左圖是訓練資料範例',70,575,580,30,'14pt',C.muted);
      const data=[['訓練',8000,C.blue],['驗證',1600,C.teal],['測試',1600,'#8A9DB1']];
      data.forEach((v,i)=>{const y=208+i*106; text(s,'Panel heading',v[0],700,y,110,35,'19pt',C.ink,true); shape(s,810,y+4,Math.round(v[1]/8000*250),22,v[2]); text(s,'Value',v[1].toLocaleString()+' 筆',1080,y,140,35,'18pt',C.ink,true);});
      text(s,'Body','三組資料使用不同的隨機種子，\n涵蓋相同的 20 類物件。',700,535,465,75,'17pt',C.muted);
    } else if(key==='pipeline') {
      s=base(presentation,'從「紫色燈泡、右側留白」到一張簡報配圖','模型負責圖形參數，配色與版面由程式套用',5,'資料來源　vector_art/model.py、render.py 與 backend.py');
      const labels=[['01','輸入條件','紫色 燈泡\n右側留白'],['02','詞彙檢查','確認物件、顏色\n與構圖'],['03','自製模型','預測形狀、座標\n與顏色角色'],['04','版面輸出','套用配色\n輸出 SVG / PNG']];
      labels.forEach((v,i)=>{const x=70+i*294; text(s,'Step',v[0],x,210,250,42,'17pt',C.teal,true); text(s,'Panel heading',v[1],x,266,250,42,'22pt',C.ink,true); shape(s,x,318,244,2,'#A6C2D4'); text(s,'Body',v[2],x,348,250,100,'18pt',C.muted);});
      text(s,'Body','系統將隨機種子和生成參數存入 JSON，方便重現同一張圖。',70,560,1100,40,'18pt',C.ink);
    } else if(key==='vector_demo') {
      s=evidenceSlide(presentation,{title:'向量模型把紫色燈泡放在畫面左側',subtitle:'輸入「紫色 燈泡 右側留白」，選擇 1920 × 1080 橫式簡報。',screen:'output/期末專案/素材/介面_向量燈泡.jpg',original:'output/期末專案/素材/原圖_向量燈泡.png',detail:'隨機種子 978863442'},6);
    } else if(key==='transparent') {
      s=evidenceSlide(presentation,{title:'透明圖示可直接放入簡報或海報',subtitle:'相機圖示保留透明背景，方便疊放在其他圖片或底色上。',screen:'output/期末專案/素材/介面_透明相機.jpg',original:'output/期末專案/素材/原圖_透明相機.png',detail:'PNG 1024 × 1024，另可下載 SVG\n隨機種子 2030714109'},7);
    } else if(key==='scratch') {
      s=evidenceSlide(presentation,{title:'擴散模型生成的杯子在放大後邊緣模糊',subtitle:'模型以 64 × 64 像素生成圖像，右圖放大呈現杯身與握把的輪廓。',screen:'output/期末專案/素材/介面_自製擴散杯子.jpg',original:'output/期末專案/素材/原圖_擴散杯子64.png',detail:'輸入「藍色 杯子 右側留白」\n隨機種子 1143307792'},8);
    } else if(key==='lora') {
      s=evidenceSlide(presentation,{title:'LoRA 在預訓練模型上調整幾何風格',subtitle:'首次生成觸發內容檢查。第二次固定種子為 42，得到藍白圓形背景。',screen:'output/期末專案/素材/介面_LoRA.jpg',original:'output/期末專案/素材/原圖_LoRA.png',detail:'Stable Diffusion 1.5 + 自訓 LoRA\n512 × 512，10 個採樣步驟'},9);
    } else if(key==='improvements') {
      s=base(presentation,'改用向量繪製，放大圖示時輪廓更清晰','擴散模型產生固定尺寸的像素圖，向量模型則先預測形狀與座標。',10,'資料來源　物件模型與向量模型訓練紀錄');
      text(s,'Panel heading','原自製擴散模型',74,188,480,40,'21pt',C.blue,true);
      text(s,'Body','原圖只有 64 × 64 像素。\n放大後，杯子邊緣變得模糊，\n部分盆栽的枝葉和盆器沒有接好。',74,245,500,160,'19pt',C.ink);
      shape(s,625,185,2,310,'#CFDDE8');
      text(s,'Panel heading','自製向量模型',690,188,480,40,'21pt',C.teal,true);
      text(s,'Body','模型以形狀和座標描述物件。\nSVG 可隨版面縮放，PNG 則依照\n指定的尺寸重新繪製。',690,245,500,160,'19pt',C.ink);
      text(s,'Body','測試時發現燈泡主色不明顯，修正訓練資料並重新訓練後，燈泡主體呈現指定的紫色。',74,555,1080,55,'16pt',C.muted);
    } else if(key==='checks') {
      s=base(presentation,'功能驗證涵蓋操作流程與圖檔輸出','測試涵蓋提示詞、模式切換與生成重現性，另驗證圖檔尺寸、留白及 SVG 結構。',11,'資料來源　自動測試、輸出檢查與乾淨環境紀錄');
      const items=[['28','自動測試通過'],['4','向量輸出尺寸已檢查'],['13','在新建 CPU 環境中\n通過的向量與介面測試']];
      items.forEach((v,i)=>{const x=76+i*370; text(s,'Value',v[0],x,200,310,80,'42pt',C.blue,true); text(s,'Body',v[1],x,296,300,70,'18pt',C.ink);});
      shape(s,76,415,1080,2,'#D0DEE8');
      text(s,'Body','測試集包含 20 類已知物件的新位置與尺寸。測試結果只反映這些變化下的表現。',76,455,1080,85,'19pt',C.muted);
    } else if(key==='ai') {
      s=base(presentation,'Codex 協助把圖示需求轉成模型與程式','專案使用 Codex 輔助規劃、撰寫訓練與介面程式、檢查輸出，並整理簡報及影片。',12,'資料來源　本專案 Codex 對話匯出頁截圖，保留完整提問與回覆首段');
      img(s,'output/期末專案/素材/Codex對話匯出截圖.png',72,178,710,416,'本專案原始提問與 Codex 回覆首段的匯出頁截圖');
      text(s,'Reflection heading','設計心得',812,187,382,56,'20pt',C.teal,true);
      text(s,'Reflection',input.reflection||'我發現，原本的自製擴散模型\n只能輸出 64 × 64 像素的圖片，\n放大後輪廓就會變得模糊。\n\n我改用向量模型預測圖形與座標，\n再依簡報或海報的尺寸繪製圖示，\n讓圖示在大版面上也能保持清晰。',812,248,405,377,'17pt',C.ink);
    } else if(key==='reflection') {
      s=base(presentation,'從生成圖示到簡報排版','同一張燈泡圖保留右側空間，加入標題後就能當作封面。',13,'圖例　第 6 頁的燈泡原圖搭配簡報文字');
      shape(s,70,193,630,356,'#DBE5F0');
      img(s,'output/期末專案/素材/原圖_向量燈泡.png',73,196,624,350,'第 6 頁的向量模型燈泡圖，示範簡報標題排版');
      text(s,'Example heading','簡報靈感圖',368,316,320,62,'29pt',C.ink,true);
      text(s,'Example subtitle','用文字產生簡報配圖',370,380,315,52,'16pt',C.muted);
      text(s,'Caption','排版示例，標題由使用者加入',69,565,625,45,'14pt',C.muted);
      text(s,'Panel heading','設計取捨',751,183,446,48,'21pt',C.blue,true);
      text(s,'Body','向量圖放大後輪廓仍然清晰。模型支援 20 類物件，每次生成一個圖示。',751,243,447,146,'17pt',C.ink);
      text(s,'Panel heading','改進方向',751,407,446,48,'21pt',C.teal,true);
      text(s,'Body','加入不同來源的圖形，比較同一物件的多種畫法，檢查輪廓與留白效果。',751,466,447,155,'17pt',C.ink);
    }
    if(!s) throw new Error('Unknown slide key: '+key);
  }
  return {added:input.keys, slideCount:presentation.slides.items.length};
}

export async function addDemoLink({presentation}) {
  const cover=presentation.slides.items[0];
  if(cover.shapes.items.find(x=>x.name==='Title')?.text.toString()!=='簡報靈感圖') throw Error('Unexpected cover');
  const uri='https://youtu.be/HG7bKUSzLaE';
  const label='YouTube Demo　'+uri;
  const link=cover.shapes.items.find(x=>x.name==='YouTube Demo') ||
    text(cover,'YouTube Demo',label,74,565,595,52,'16pt','#1669A6',true);
  link.text=label;
  link.text.style={fontFamily:FONT,fontSize:'16pt',color:'#1669A6',bold:true,underline:true};
  link.hyperlink={uri,isExternal:true};
  return {label:link.text.toString(),href:link.hyperlink?.uri};
}

export async function addGitHubLink({presentation}) {
  const cover=presentation.slides.items[0];
  if(cover.shapes.items.find(x=>x.name==='Title')?.text.toString()!=='簡報靈感圖') throw Error('Unexpected cover');
  const uri='https://github.com/Mikeaul/taica-slide-art';
  const label='GitHub　'+uri;
  const link=cover.shapes.items.find(x=>x.name==='GitHub') ||
    text(cover,'GitHub',label,74,620,700,52,'16pt','#1669A6',true);
  link.text=label;
  link.text.style={fontFamily:FONT,fontSize:'16pt',color:'#1669A6',bold:true,underline:true};
  link.hyperlink={uri,isExternal:true};
  return {label:link.text.toString(),href:link.hyperlink?.uri};
}

export async function reviseCourseDeck({presentation,input}) {
  const pages=presentation.slides.items;
  if(pages.length!==13||pages[0].shapes.items.find(x=>x.name==='Title')?.text.toString()!=='簡報靈感圖') throw Error('Unexpected presentation');
  const cover=pages[0];
  const byName=n=>cover.shapes.items.find(x=>x.name===n);
  const kicker=byName('Kicker');
  kicker.text='TAICA_生成式AI：文字與圖像生成的原理與實務';
  kicker.text.style={fontFamily:FONT,fontSize:'16pt',color:C.blue,bold:true};
  const author=byName('Author');
  author.text='宜蘭大學　羅健銘　B1243026';
  author.position={left:74,top:483,width:660,height:60};
  byName('Video placeholder')?.delete();
  await addDemoLink({presentation});
  await addGitHubLink({presentation});
  byName('Title').position={left:72,top:205,width:695,height:94};
  byName('Subtitle').position={left:74,top:310,width:680,height:67};
  for(const page of pages.slice(1,11)){
    for(const element of page.shapes.items){
      const before=element.text.toString();
      let updated=before;
      for(const [from,to] of Object.entries(input.edits||{}))updated=updated.replaceAll(from.replaceAll('\\n','\n'),to.replaceAll('\\n','\n'));
      if(before===updated)continue;
      element.text=updated;
    }
  }
  const training=pages[2].shapes.items[9];
  training.text='600,272 個參數\n訓練 3,000 步';
  for (const n of [5,6,7,8]){
    const detail=pages[n].shapes.items[7];
    detail.position={left:612,top:565,width:578,height:84};
  }
  for (const n of [12,11]){
    const s=pages[n];
    for (const el of [...s.shapes.items,...s.images.items])el.delete();
  }
  let index=11;
  const existing={slides:{add:()=>pages[index++],items:pages}};
  return addBatch({presentation:existing,input:{keys:['ai','reflection'],reflection:input.reflection}});
}
