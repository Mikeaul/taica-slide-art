const path = require('path');
process.env.PLAYWRIGHT_BROWSERS_PATH = path.resolve('.cache/playwright-browsers');
const { chromium } = require('C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1130-87-0_26.1130.87.0_x64__3k8sg7r9htsxt/dependencies/node/node_modules/playwright');

(async () => {
  const browser = await chromium.launch({executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true,args:['--disable-background-networking']});
  const context = await browser.newContext({viewport:{width:1600,height:900},recordVideo:{dir:'.cache/final-project/ui-recording',size:{width:1280,height:720}}});
  const page = await context.newPage();
  const started = Date.now();
  const log = message => console.log(`${((Date.now()-started)/1000).toFixed(1)}s ${message}`);
  try {
    await page.goto('http://127.0.0.1:7869/', {waitUntil:'domcontentloaded',timeout:30000});
    await page.locator('textarea').first().waitFor({timeout:30000});
    await page.waitForTimeout(1200);
    const input = page.locator('textarea').first();
    await input.scrollIntoViewIfNeeded();
    await input.click();
    await input.fill('紫色 燈泡 右側留白');
    log('entered prompt');
    await page.waitForTimeout(1500);
    await page.getByRole('button',{name:'準備提示詞'}).click();
    await page.getByText('已確認自訓模型的條件',{exact:false}).first().waitFor({state:'visible',timeout:90000});
    await page.waitForTimeout(700);
    const sizeLabel = page.getByText('輸出尺寸',{exact:true}).first();
    await sizeLabel.scrollIntoViewIfNeeded();
    const combo = sizeLabel.locator('xpath=../..').locator('input').first();
    await combo.click({timeout:10000});
    await page.getByText('簡報橫式',{exact:false}).last().click({timeout:10000});
    log('selected presentation size');
    await page.waitForTimeout(1000);
    await page.getByText('進階設定',{exact:true}).click();
    await page.getByRole('checkbox',{name:'使用隨機種子'}).uncheck();
    await page.getByRole('spinbutton').first().fill('978863442');
    await page.waitForTimeout(700);
    await page.getByRole('button',{name:'生成圖片'}).click();
    log('clicked generate');
    await page.getByText('檔案已儲存在',{exact:false}).first().waitFor({state:'visible',timeout:60000});
    log('generated');
    await page.waitForFunction(() => Array.from(document.images).some(img => img.currentSrc.includes('file=') && img.naturalWidth >= 512), null, {timeout:15000});
    log('result image loaded');
    await page.evaluate(() => window.scrollTo({top: 0, behavior: 'smooth'}));
    await page.waitForTimeout(2800);
    log('finished');
  } finally {
    await context.close();
    await browser.close();
  }
})().catch(error => { console.error(error.stack || error.message); process.exit(1); });
