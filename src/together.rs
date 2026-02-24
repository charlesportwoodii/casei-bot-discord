use reqwest::Client as HttpClient;
use serde::Deserialize;
use std::time::Duration;
use tracing::info;

#[derive(Debug, Deserialize)]
struct EmbeddingResponse {
    data: Vec<EmbeddingData>,
}

#[derive(Debug, Deserialize)]
struct EmbeddingData {
    embedding: Vec<f32>,
}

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

/// Embed a batch of texts via Together.ai embeddings API.
pub async fn embed_texts(
    http: &HttpClient,
    api_key: &str,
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
        .post("https://api.together.xyz/v1/embeddings")
        .header("Authorization", format!("Bearer {api_key}"))
        .json(&body)
        .timeout(Duration::from_secs(60))
        .send()
        .await?;

    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        return Err(format!("Together embeddings API error {status}: {body}").into());
    }

    let embedding_resp: EmbeddingResponse = resp.json().await?;
    Ok(embedding_resp.data.into_iter().map(|d| d.embedding).collect())
}

/// Embed a single text.
pub async fn embed_single(
    http: &HttpClient,
    api_key: &str,
    model: &str,
    text: &str,
) -> Result<Vec<f32>, Box<dyn std::error::Error + Send + Sync>> {
    let results = embed_texts(http, api_key, model, &[text.to_string()]).await?;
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
