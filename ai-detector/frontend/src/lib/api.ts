import axios from 'axios'

const API_BASE = import.meta.env.VITE_API_URL ?? ''
const API_KEY = import.meta.env.VITE_API_KEY ?? ''

export const api = axios.create({
  baseURL: API_BASE,
  headers: API_KEY ? { 'X-API-Key': API_KEY } : {},
})
