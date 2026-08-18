import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// 开发代理:前端 5173 -> 后端 8000
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": { target: "http://localhost:8000", changeOrigin: true },
      "/static": { target: "http://localhost:8000", changeOrigin: true },
    },
  },
});
