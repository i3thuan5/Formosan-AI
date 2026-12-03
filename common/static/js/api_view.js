// 網址有 ?view=api 就顯示 Gradio API 文件。
// Gradio 6 干焦佇滑鼠囥佇 footer「Use via API」頂懸抑是揤落去ê時，
// 才會載入 API 文件ê元件；直接開 ?view=api ê網址，view 雖然是 api，
// 元件猶未載入，所以啥物都無顯示。footer 予 common.css 藏起來，
// 這馬改用程式揤 .show-api 兩擺：頭一擺關掉，第二擺載入元件閣開起來。
(function () {
  'use strict';

  if (new URLSearchParams(window.location.search).get('view') !== 'api') {
    return;
  }

  const TAN_SIONG_KU_MS = 30000;

  function phah() {
    const button = document.querySelector('gradio-app button.show-api');
    if (!button) {
      return false;
    }
    button.click();
    button.click();
    return true;
  }

  function tan() {
    if (phah()) {
      return;
    }
    const observer = new MutationObserver(function () {
      if (phah()) {
        observer.disconnect();
      }
    });
    observer.observe(document.documentElement, { childList: true, subtree: true });
    setTimeout(function () { observer.disconnect(); }, TAN_SIONG_KU_MS);
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', tan);
  } else {
    tan();
  }
})();
