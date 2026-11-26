#!/bin/bash
# Kaggle CLI 2.2.5 的 OAuth 访问令牌约 3 小时过期，且不会自动续期；
# `kaggle auth print-access-token` 会用 refresh token 换新令牌 → 每次调用前刷新一次。
DIR="$(cd "$(dirname "$0")/../.." && pwd)"
KAGGLE_API_TOKEN="$("$DIR/.venv/bin/kaggle" auth print-access-token 2>/dev/null)" exec "$DIR/.venv/bin/kaggle" "$@"
