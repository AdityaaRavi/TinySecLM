/**
 * @fileoverview Browser entry point for the TinySecLM reference playground.
 *
 * It locates the Vite host element, loads global styles, and mounts the React
 * application in strict mode. All application behavior begins in App.
 */

import { StrictMode } from "react";
import { createRoot } from "react-dom/client";

import { App } from "./App";
import "./styles.css";

const root = document.getElementById("root");
if (!root) throw new Error("missing #root element");

createRoot(root).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
