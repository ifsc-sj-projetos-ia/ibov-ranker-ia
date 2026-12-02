"""Camada OPCIONAL: reescreve o resumo determinístico com um LLM local (Ollama).

O LLM não calcula nem decide nada; recebe apenas o texto/métricas já prontos.
Se o Ollama não estiver rodando, devolve None e o app usa o texto de template.
"""
from __future__ import annotations

import requests

OLLAMA_URL = "http://localhost:11434/api/generate"

PROMPT = """Você é um assistente que explica análises de carteira de ações para um investidor pessoa física.
Reescreva o resumo abaixo em português, em no máximo 6 frases, de forma clara e neutra.
Regras:
- Use SOMENTE os números presentes no resumo. Não invente dados.
- Não recomende comprar ou vender; descreva riscos e sinais.
- Termine lembrando que o modelo é estatístico e não é recomendação de investimento.

Resumo:
{summary}

Alertas:
{alerts}
"""


def ollama_available(timeout: float = 1.5) -> bool:
    try:
        return requests.get("http://localhost:11434/api/tags", timeout=timeout).ok
    except requests.RequestException:
        return False


def rewrite_with_llm(summary: str, alerts: list[str], model: str = "llama3.1:8b",
                     timeout: float = 120) -> str | None:
    try:
        r = requests.post(OLLAMA_URL, json={
            "model": model,
            "prompt": PROMPT.format(summary=summary, alerts="\n".join(f"- {a}" for a in alerts) or "nenhum"),
            "stream": False,
            "options": {"temperature": 0.2},
        }, timeout=timeout)
        r.raise_for_status()
        return r.json().get("response", "").strip() or None
    except requests.RequestException:
        return None
