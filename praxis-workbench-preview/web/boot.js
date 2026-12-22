"use strict";

// The native host sets this flag before the document starts loading.
const LIVE = window.praxisLiveMode === true;
const sources = LIVE ? ["live.js", "settings.js"] : ["scenarios.js"];
for (const src of [...sources, "workbench.js"]) {
  const script = document.createElement("script");
  script.async = false;
  script.src = src;
  document.head.append(script);
}
