use reqwest::Client as HttpClient;
use serde::Deserialize;
use std::time::Duration;
use tracing::info;

// ─── Ollama Embeddings ───────────────────────────────────

#[derive(Debug, Deserialize)]
struct OllamaEmbedResponse {
    embeddings: Vec<Vec<f32>>,
}

// ─── Together.ai Chat ────────────────────────────────────

#[derive(Debug, Deserialize)]
struct ChatResponse {
    choices: Vec<ChatChoice>,
}

#[derive(Debug, Deserialize)]
struct ChatChoice {
    message: ChatMessage,
}

#[derive(Debug, Deserialize)]
struct ChatMessage {
    content: String,
}

/// Embed a batch of texts via Ollama /api/embed endpoint.
pub async fn embed_texts(
    http: &HttpClient,
    ollama_url: &str,
    model: &str,
    texts: &[String],
) -> Result<Vec<Vec<f32>>, Box<dyn std::error::Error + Send + Sync>> {
    if texts.is_empty() {
        return Ok(Vec::new());
    }

    let body = serde_json::json!({
        "model": model,
        "input": texts,
    });

    let resp = http
        .post(format!("{ollama_url}/api/embed"))
        .json(&body)
        .timeout(Duration::from_secs(120))
        .send()
        .await?;

    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        return Err(format!("Ollama embed API error {status}: {body}").into());
    }

    let embed_resp: OllamaEmbedResponse = resp.json().await?;
    Ok(embed_resp.embeddings)
}

/// Embed a single text via Ollama.
pub async fn embed_single(
    http: &HttpClient,
    ollama_url: &str,
    model: &str,
    text: &str,
) -> Result<Vec<f32>, Box<dyn std::error::Error + Send + Sync>> {
    let results = embed_texts(http, ollama_url, model, &[text.to_string()]).await?;
    results
        .into_iter()
        .next()
        .ok_or_else(|| "No embedding returned".into())
}

/// Call Together.ai chat completions API and return the raw content string.
pub async fn chat_completion(
    http: &HttpClient,
    api_key: &str,
    model: &str,
    system_prompt: &str,
    user_message: &str,
    max_tokens: u32,
    temperature: f64,
) -> Result<String, Box<dyn std::error::Error + Send + Sync>> {
    let body = serde_json::json!({
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
    });

    let resp = http
        .post("https://api.together.xyz/v1/chat/completions")
        .header("Authorization", format!("Bearer {api_key}"))
        .json(&body)
        .timeout(Duration::from_secs(30))
        .send()
        .await?;

    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        return Err(format!("Together chat API error {status}: {body}").into());
    }

    let chat_resp: ChatResponse = resp.json().await?;
    let raw = chat_resp
        .choices
        .first()
        .map(|c| c.message.content.clone())
        .unwrap_or_default();

    info!("Together raw response: {}", &raw[..raw.len().min(200)]);
    Ok(raw)
}

/// Clean LLM response: strip </think> tags and markdown code fences.
pub fn clean_llm_response(raw: &str) -> &str {
    let without_think = if let Some(end) = raw.find("</think>") {
        raw[end + 8..].trim()
    } else {
        raw.trim()
    };
    without_think
        .trim_start_matches("```json")
        .trim_start_matches("```")
        .trim_end_matches("```")
        .trim()
}
