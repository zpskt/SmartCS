/** Axios 实例:统一 baseURL、Token 注入、响应解包、401 跳转。 */
import axios from "axios";

export interface ApiResponse<T> {
  code: number;
  message: string;
  data: T;
}

export class ApiError extends Error {
  constructor(
    public code: number,
    message: string,
    public data?: unknown,
  ) {
    super(message);
  }
}

const client = axios.create({
  baseURL: "/api/v1",
  timeout: 120_000,
});

// 请求拦截:注入 Token
client.interceptors.request.use((config) => {
  const token = localStorage.getItem("access_token");
  if (token) {
    config.headers.Authorization = `Bearer ${token}`;
  }
  return config;
});

// 响应拦截:业务码非 0 视为错误;401 清空登录态并跳转
client.interceptors.response.use(
  (resp) => resp,
  (error) => {
    const status = error.response?.status;
    if (status === 401) {
      localStorage.removeItem("access_token");
      localStorage.removeItem("refresh_token");
      localStorage.removeItem("user");
      if (!window.location.pathname.startsWith("/login")) {
        window.location.href = "/login";
      }
    }
    const msg =
      error.response?.data?.message || error.message || "网络请求失败";
    return Promise.reject(
      new ApiError(status || -1, msg, error.response?.data?.data),
    );
  },
);

/** 统一解包:返回 data.data(业务成功时 code === 0) */
async function unwrap<T>(promise: Promise<{ data: ApiResponse<T> }>): Promise<T> {
  const resp = await promise;
  const body = resp.data;
  if (body.code !== 0) {
    throw new ApiError(body.code, body.message, body.data);
  }
  return body.data;
}

export const api = {
  get<T>(url: string, params?: Record<string, unknown>): Promise<T> {
    return unwrap(client.get<ApiResponse<T>>(url, { params }));
  },
  post<T>(url: string, body?: unknown): Promise<T> {
    return unwrap(client.post<ApiResponse<T>>(url, body));
  },
  postForm<T>(url: string, form: FormData): Promise<T> {
    return unwrap(client.post<ApiResponse<T>>(url, form));
  },
  delete<T>(url: string): Promise<T> {
    return unwrap(client.delete<ApiResponse<T>>(url));
  },
};
