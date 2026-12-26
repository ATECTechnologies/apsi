import React from "react";
import { createRoot } from "react-dom/client";
import App from "./App.jsx";
import "./styles.css";
import { mockSetup } from "./mock.js";

// Opening dist/index.html in a normal browser (no Electron) shows a working preview.
if (!window.setup) {
  window.setup = mockSetup();
  window.__previewPage = new URLSearchParams(location.search).get("page");   // e.g. index.html?page=system
}

createRoot(document.getElementById("root")).render(<App />);
