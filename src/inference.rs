use reqwest::Client as HttpClient;
use serde::Deserialize;
use std::time::Duration;
use tracing::info;

type BoxError = Box<dyn std::error::Error + Send + Sync>;

// ─── OpenAI-compatible wire types (DO serverless inference) ──

#[derive(Debug, Deserialize)]
struct EmbedResponse {
    data: Vec<EmbedData>,
}

#[derive(Debug, Deserialize)]
struct EmbedData {
    index: usize,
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
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    tool_calls: Vec<ToolCall>,
}

#[derive(Debug, Deserialize)]
struct ToolCall {
    function: ToolCallFunction,
}

#[derive(Debug, Deserialize)]
struct ToolCallFunction {
    arguments: String,
}

/// The gate model's decision, produced via a forced tool call.
/// No message field exists — the gate is structurally unable to write a reply.
#[derive(Debug, Deserialize)]
pub struct GateDecision {
    pub is_question: bool,
    pub answerable_from_context: bool,
}

/// Embed a batch of texts via the DO /embeddings endpoint.
pub async fn embed_texts(
    http: &HttpClient,
    base_url: &str,
    api_key: &str,
    model: &str,
    texts: &[String],
) -> Result<Vec<Vec<f32>>, BoxError> {
    if texts.is_empty() {
        return Ok(Vec::new());
    }

    let body = serde_json::json!({
        "model": model,
        "input": texts,
    });

    let resp = http
        .post(format!("{base_url}/embeddings"))
        .header("Authorization", format!("Bearer {api_key}"))
        .json(&body)
        .timeout(Duration::from_secs(120))
        .send()
        .await?;

    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        return Err(format!("DO embeddings API error {status}: {body}").into());
    }

    let embed_resp: EmbedResponse = resp.json().await?;
    sorted_embeddings(embed_resp.data, texts.len())
}

/// Order vectors by index and verify the count matches the input.
fn sorted_embeddings(mut data: Vec<EmbedData>, expected: usize) -> Result<Vec<Vec<f32>>, BoxError> {
    data.sort_by_key(|d| d.index);
    if data.len() != expected {
        return Err(format!(
            "DO embeddings returned {} vectors for {} inputs",
            data.len(),
            expected
        )
        .into());
    }
    Ok(data.into_iter().map(|d| d.embedding).collect())
}

/// Embed a single text.
pub async fn embed_single(
    http: &HttpClient,
    base_url: &str,
    api_key: &str,
    model: &str,
    text: &str,
) -> Result<Vec<f32>, BoxError> {
    let results = embed_texts(http, base_url, api_key, model, &[text.to_string()]).await?;
    results
        .into_iter()
        .next()
        .ok_or_else(|| "No embedding returned".into())
}

/// Chat completion returning plain prose — no JSON wrapping, nothing to parse.
#[allow(clippy::too_many_arguments)]
pub async fn chat_completion(
    http: &HttpClient,
    base_url: &str,
    api_key: &str,
    model: &str,
    system_prompt: &str,
    user_message: &str,
    max_tokens: u32,
    temperature: f64,
) -> Result<String, BoxError> {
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
        .post(format!("{base_url}/chat/completions"))
        .header("Authorization", format!("Bearer {api_key}"))
        .json(&body)
        .timeout(Duration::from_secs(60))
        .send()
        .await?;

    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        return Err(format!("DO chat API error {status}: {body}").into());
    }

    let chat: ChatResponse = resp.json().await?;
    let content = chat
        .choices
        .first()
        .and_then(|c| c.message.content.clone())
        .unwrap_or_default();

    let preview: String = content.chars().take(200).collect();
    info!("DO generation response: {preview}");
    Ok(content)
}

/// Gate call: booleans only, via a forced tool call. The schema has no
/// message field, so the gate cannot produce a reply even if it wants to.
pub async fn gate_check(
    http: &HttpClient,
    base_url: &str,
    api_key: &str,
    model: &str,
    system_prompt: &str,
    user_message: &str,
) -> Result<GateDecision, BoxError> {
    let body = serde_json::json!({
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        "tools": [{
            "type": "function",
            "function": {
                "name": "gate_decision",
                "description": "Report whether the bot should answer this Discord message.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "is_question": {
                            "type": "boolean",
                            "description": "True only if the message asks a factual question about Bedrock Voice Chat."
                        },
                        "answerable_from_context": {
                            "type": "boolean",
                            "description": "True only if the provided context contains a specific, direct answer to the question."
                        }
                    },
                    "required": ["is_question", "answerable_from_context"],
                    "additionalProperties": false
                }
            }
        }],
        "tool_choice": {"type": "function", "function": {"name": "gate_decision"}},
        "max_tokens": 100,
        "temperature": 0,
    });

    let resp = http
        .post(format!("{base_url}/chat/completions"))
        .header("Authorization", format!("Bearer {api_key}"))
        .json(&body)
        .timeout(Duration::from_secs(30))
        .send()
        .await?;

    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        return Err(format!("DO gate API error {status}: {body}").into());
    }

    let chat: ChatResponse = resp.json().await?;
    parse_gate_decision(&chat)
}

fn parse_gate_decision(chat: &ChatResponse) -> Result<GateDecision, BoxError> {
    let args = chat
        .choices
        .first()
        .and_then(|c| c.message.tool_calls.first())
        .map(|t| t.function.arguments.as_str())
        .ok_or("gate model returned no tool call")?;
    Ok(serde_json::from_str(args)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_gate_tool_call() {
        let raw = r#"{
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "gate_decision",
                            "arguments": "{\"is_question\": true, \"answerable_from_context\": false}"
                        }
                    }]
                }
            }]
        }"#;
        let chat: ChatResponse = serde_json::from_str(raw).unwrap();
        let gate = parse_gate_decision(&chat).unwrap();
        assert!(gate.is_question);
        assert!(!gate.answerable_from_context);
    }

    #[test]
    fn errors_when_no_tool_call() {
        let raw = r#"{"choices": [{"message": {"role": "assistant", "content": "hello"}}]}"#;
        let chat: ChatResponse = serde_json::from_str(raw).unwrap();
        assert!(parse_gate_decision(&chat).is_err());
    }

    #[test]
    fn embeddings_sorted_by_index() {
        let data = vec![
            EmbedData {
                index: 1,
                embedding: vec![2.0],
            },
            EmbedData {
                index: 0,
                embedding: vec![1.0],
            },
        ];
        let out = sorted_embeddings(data, 2).unwrap();
        assert_eq!(out, vec![vec![1.0], vec![2.0]]);
    }

    #[test]
    fn embeddings_count_mismatch_errors() {
        let data = vec![EmbedData {
            index: 0,
            embedding: vec![1.0],
        }];
        assert!(sorted_embeddings(data, 2).is_err());
    }
}
