use crate::config::AppState;
use crate::db::{self, ChunkRow};
use crate::together;
use crate::wiki::SeeAlso;
use serde::Deserialize;
use std::collections::HashSet;
use tracing::info;

#[derive(Debug, Deserialize)]
struct LlmResponse {
    #[serde(default)]
    confidence: f64,
    #[serde(default)]
    message: String,
    #[serde(default, rename = "response-intent")]
    response_intent: bool,
}

pub enum RagResult {
    Answer {
        message: String,
        confidence: f64,
        sources: String,
        raw_response: String,
        top_similarity: f64,
        chunks_retrieved: i32,
    },
    NoResponse {
        gate_reason: String,
        top_similarity: Option<f64>,
        chunks_retrieved: Option<i32>,
        llm_confidence: Option<f64>,
        llm_response_intent: Option<bool>,
        llm_message: Option<String>,
        llm_raw_response: Option<String>,
    },
}

pub async fn answer_question(
    state: &AppState,
    question: &str,
    mentioned: bool,
) -> Result<RagResult, Box<dyn std::error::Error + Send + Sync>> {
    // 1. Embed the question
    let query_embedding = together::embed_single(
        &state.http,
        &state.together_api_key,
        &state.embedding_model,
        question,
    )
    .await?;

    // 2. Vector search (top-5)
    let results = db::search_chunks(&state.db, &query_embedding, 5);
    let top_similarity = results.first().map(|(_, sim)| *sim as f64).unwrap_or(0.0);
    let chunks_retrieved = results.len() as i32;

    info!(
        "Vector search: {} results, top similarity: {:.3}",
        chunks_retrieved, top_similarity
    );

    // 3. Gate 1: Similarity threshold
    if !mentioned {
        if top_similarity < state.review_threshold {
            info!("Below review threshold ({:.3} < {:.3}), silently ignoring", top_similarity, state.review_threshold);
            return Ok(RagResult::NoResponse {
                gate_reason: "similarity_low".to_string(),
                top_similarity: Some(top_similarity),
                chunks_retrieved: Some(chunks_retrieved),
                llm_confidence: None,
                llm_response_intent: None,
                llm_message: None,
                llm_raw_response: None,
            });
        }

        if top_similarity < state.similarity_threshold {
            info!("Below similarity threshold ({:.3} < {:.3}), logging for review", top_similarity, state.similarity_threshold);
            return Ok(RagResult::NoResponse {
                gate_reason: "similarity_review".to_string(),
                top_similarity: Some(top_similarity),
                chunks_retrieved: Some(chunks_retrieved),
                llm_confidence: None,
                llm_response_intent: None,
                llm_message: None,
                llm_raw_response: None,
            });
        }
    }

    // 4. Build context from top results (up to 3 that pass threshold)
    let context_chunks: Vec<&(ChunkRow, f32)> = results
        .iter()
        .filter(|(_, sim)| *sim as f64 >= state.review_threshold)
        .take(3)
        .collect();

    let context = build_context(&context_chunks);

    // 5. Build prompt and generate
    let system_prompt = build_system_prompt();
    let user_message = format!("{context}\n\nUser question: {question}");

    let raw_response = together::chat_completion(
        &state.http,
        &state.together_api_key,
        &state.generation_model,
        &system_prompt,
        &user_message,
        600,
        0.1,
    )
    .await?;

    // 6. Parse JSON response
    let cleaned = together::clean_llm_response(&raw_response);
    let llm: LlmResponse = match serde_json::from_str(cleaned) {
        Ok(r) => r,
        Err(e) => {
            tracing::error!("Failed to parse LLM JSON: {e} — raw: {cleaned}");
            return Ok(RagResult::NoResponse {
                gate_reason: "json_parse_error".to_string(),
                top_similarity: Some(top_similarity),
                chunks_retrieved: Some(chunks_retrieved),
                llm_confidence: None,
                llm_response_intent: None,
                llm_message: None,
                llm_raw_response: Some(raw_response),
            });
        }
    };

    info!(
        "LLM response: intent={}, confidence={:.2}, message_len={}",
        llm.response_intent,
        llm.confidence,
        llm.message.len()
    );

    // 7. Gate 2: LLM confidence
    if !llm.response_intent {
        info!("LLM says no response intent");
        return Ok(RagResult::NoResponse {
            gate_reason: "no_intent".to_string(),
            top_similarity: Some(top_similarity),
            chunks_retrieved: Some(chunks_retrieved),
            llm_confidence: Some(llm.confidence),
            llm_response_intent: Some(false),
            llm_message: Some(llm.message),
            llm_raw_response: Some(raw_response),
        });
    }

    if llm.confidence < state.generation_confidence_threshold && !mentioned {
        info!(
            "LLM confidence below threshold ({:.2} < {:.2})",
            llm.confidence, state.generation_confidence_threshold
        );
        return Ok(RagResult::NoResponse {
            gate_reason: "low_confidence".to_string(),
            top_similarity: Some(top_similarity),
            chunks_retrieved: Some(chunks_retrieved),
            llm_confidence: Some(llm.confidence),
            llm_response_intent: Some(true),
            llm_message: Some(llm.message),
            llm_raw_response: Some(raw_response),
        });
    }

    // 8. Format source links
    let sources = format_source_links(&context_chunks);

    Ok(RagResult::Answer {
        message: llm.message,
        confidence: llm.confidence,
        sources,
        raw_response,
        top_similarity,
        chunks_retrieved,
    })
}

fn build_system_prompt() -> String {
    r#"You are Casei, a helpful assistant for the Bedrock Voice Chat Discord server.

Rules:
- Answer based ONLY on the provided context.
- If the context does not fully answer the question or is not relevant, set response-intent to false.
- Keep answers concise and Discord-friendly (under 1800 characters).
- Use Discord markdown formatting where helpful.
- Do not include source URLs in your message — they will be appended automatically.

You MUST respond with valid JSON in this exact format (no other text):
{
    "confidence": <float 0.0 to 1.0>,
    "message": "<your response or empty string>",
    "response-intent": <true or false>
}"#
    .to_string()
}

fn build_context(chunks: &[&(ChunkRow, f32)]) -> String {
    let mut ctx = String::from("Context:");
    for (chunk, sim) in chunks {
        let section = chunk.section.as_deref().unwrap_or("Overview");
        ctx.push_str(&format!(
            "\n--- Source: {} > {} (relevance: {:.2}) ---\n{}\n---",
            chunk.page_title, section, sim, chunk.content
        ));
    }
    ctx
}

fn format_source_links(chunks: &[&(ChunkRow, f32)]) -> String {
    let mut seen_urls = HashSet::new();
    let mut links = Vec::new();

    for (chunk, _) in chunks {
        // Add see_also links
        if let Ok(see_also) = serde_json::from_str::<Vec<SeeAlso>>(&chunk.see_also_json) {
            for sa in see_also {
                if seen_urls.insert(sa.url.clone()) {
                    links.push(format!("  {}: {}", sa.label, sa.url));
                }
            }
        }

        // Add wiki source URL
        if seen_urls.insert(chunk.source_url.clone()) {
            links.push(format!("  Wiki: {}", chunk.source_url));
        }
    }

    if links.is_empty() {
        String::new()
    } else {
        format!("**Sources:**\n{}", links.join("\n"))
    }
}
