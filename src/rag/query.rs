use crate::config::AppState;
use crate::db::{self, ChunkRow};
use crate::inference;
use crate::wiki::SeeAlso;
use std::collections::HashSet;
use tracing::info;

pub enum RagResult {
    Answer {
        message: String,
        sources: String,
        top_similarity: f64,
        chunks_retrieved: i32,
    },
    NoResponse {
        gate_reason: String,
        top_similarity: Option<f64>,
        chunks_retrieved: Option<i32>,
        gate_answerable: Option<bool>,
    },
}

pub async fn answer_question(
    state: &AppState,
    question: &str,
) -> Result<RagResult, Box<dyn std::error::Error + Send + Sync>> {
    // 1. Embed the question
    let query_embedding = inference::embed_single(
        &state.http,
        &state.do_base_url,
        &state.do_api_key,
        &state.embedding_model,
        question,
    )
    .await?;

    // 2. Vector search (top-5)
    let results = db::search_chunks(&state.db, &query_embedding, 5);
    let top_similarity = results.first().map(|(_, sim)| *sim as f64).unwrap_or(0.0);
    let chunks_retrieved = results.len() as i32;
    info!(
        "Vector search: {} results\n{}",
        chunks_retrieved,
        format_matched_chunks(&results)
    );

    // 3. Single similarity floor — the only numeric gate.
    if top_similarity < state.similarity_threshold {
        info!(
            "GATE: similarity_low ({:.3} < {:.3})",
            top_similarity, state.similarity_threshold
        );
        return Ok(RagResult::NoResponse {
            gate_reason: "similarity_low".to_string(),
            top_similarity: Some(top_similarity),
            chunks_retrieved: Some(chunks_retrieved),
            gate_answerable: None,
        });
    }

    // 4. Context from top chunks at/above the floor
    let context_chunks: Vec<&(ChunkRow, f32)> = results
        .iter()
        .filter(|(_, sim)| *sim as f64 >= state.similarity_threshold)
        .take(3)
        .collect();
    let context = build_context(&context_chunks);

    // 5. Gate call: schema-constrained booleans, structurally unable to chat.
    let gate_input = format!("{context}\n\nUser message: {question}");
    let gate = inference::gate_check(
        &state.http,
        &state.do_base_url,
        &state.do_api_key,
        &state.gate_model,
        &state.gate_prompt,
        &gate_input,
    )
    .await?;
    info!(
        "Gate: is_question={} answerable={}",
        gate.is_question, gate.answerable_from_context
    );

    if !gate.is_question || !gate.answerable_from_context {
        let reason = if !gate.is_question {
            "not_a_question"
        } else {
            "not_answerable"
        };
        return Ok(RagResult::NoResponse {
            gate_reason: reason.to_string(),
            top_similarity: Some(top_similarity),
            chunks_retrieved: Some(chunks_retrieved),
            gate_answerable: Some(gate.answerable_from_context),
        });
    }

    // 6. Generation: plain prose, nothing to parse.
    let user_message = format!("{context}\n\nUser question: {question}");
    let message = inference::chat_completion(
        &state.http,
        &state.do_base_url,
        &state.do_api_key,
        &state.generation_model,
        &state.system_prompt,
        &user_message,
        600,
        0.1,
    )
    .await?
    .trim()
    .to_string();

    if message.is_empty() {
        return Ok(RagResult::NoResponse {
            gate_reason: "empty_generation".to_string(),
            top_similarity: Some(top_similarity),
            chunks_retrieved: Some(chunks_retrieved),
            gate_answerable: Some(true),
        });
    }

    Ok(RagResult::Answer {
        message,
        sources: format_source_links(&context_chunks),
        top_similarity,
        chunks_retrieved,
    })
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
                    links.push(format!("  {}: <{}>", sa.label, sa.url));
                }
            }
        }

        // Add wiki source URL
        if seen_urls.insert(chunk.source_url.clone()) {
            links.push(format!("  Wiki: <{}>", chunk.source_url));
        }
    }

    if links.is_empty() {
        String::new()
    } else {
        format!("**Sources:**\n{}", links.join("\n"))
    }
}

fn format_matched_chunks(results: &[(ChunkRow, f32)]) -> String {
    results
        .iter()
        .enumerate()
        .map(|(i, (chunk, sim))| {
            let section = chunk.section.as_deref().unwrap_or("—");
            format!(
                "  #{}: {:.3} | {} > {} [{}]",
                i + 1,
                sim,
                chunk.page_title,
                section,
                chunk.source_url
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}
