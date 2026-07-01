# ---- Build stage: compile React frontend ----
FROM node:22-slim AS builder

WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci

COPY . .

# Build-time API base URL: /api prefix (nginx reverse proxy strips it)
ENV VITE_API_BASE_URL=/api
RUN npm run build

# ---- Runtime stage: nginx serve static files ----
FROM nginx:alpine

COPY --from=builder /app/dist /usr/share/nginx/html

# Custom nginx config (mounted via volume in compose)
RUN rm /etc/nginx/conf.d/default.conf

EXPOSE 80
