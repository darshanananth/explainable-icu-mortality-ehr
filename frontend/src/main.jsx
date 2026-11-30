import React from "react";
import ReactDOM from "react-dom/client";
import App from "./App";
import { ThemeAndChartProvider } from "./context/ThemeAndChartContext";
import "./index.css";

ReactDOM.createRoot(document.getElementById("root")).render(
  <React.StrictMode>
    <ThemeAndChartProvider>
      <App />
    </ThemeAndChartProvider>
  </React.StrictMode>
);
