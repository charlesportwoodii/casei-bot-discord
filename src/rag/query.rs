use crate::config::AppState;
use crate::db::{self, ChunkRow};
use crate::inference;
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
    conversation: &str,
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

    let conversation_block = if conversation.is_empty() {
        String::new()
    } else {
        format!("\n\n{conversation}")
    };

    // 5a. Stage 1 — is this even a question? No wiki context, ~110 tokens.
    let intent = inference::intent_check(
        &state.http,
        &state.do_base_url,
        &state.do_api_key,
        &state.gate_model,
        &state.intent_prompt,
        &build_intent_input(question, conversation),
    )
    .await
    .map_err(|e| format!("intent stage: {e}"))?;
    info!("Gate stage 1: is_question={}", intent.is_question);

    if !intent.is_question {
        return Ok(RagResult::NoResponse {
            gate_reason: "not_a_question".to_string(),
            top_similarity: Some(top_similarity),
            chunks_retrieved: Some(chunks_retrieved),
            // Stage 2 never ran, so answerability is unknown, not false.
            gate_answerable: None,
        });
    }

    // 5b. Stage 2 — does the context answer it? Narrower than generation's view.
    let gate_chunks = &context_chunks[..state.gate_context_chunks.min(context_chunks.len())];
    let gate_input = format!(
        "{}{conversation_block}\n\nUser message: {question}",
        build_context(gate_chunks)
    );
    let answerability = inference::answerability_check(
        &state.http,
        &state.do_base_url,
        &state.do_api_key,
        &state.gate_model,
        &state.answerability_prompt,
        &gate_input,
    )
    .await
    .map_err(|e| format!("answerability stage: {e}"))?;
    info!(
        "Gate stage 2: answerable={} ({} chunk(s))",
        answerability.answerable_from_context,
        gate_chunks.len()
    );

    if !answerability.answerable_from_context {
        return Ok(RagResult::NoResponse {
            gate_reason: "not_answerable".to_string(),
            top_similarity: Some(top_similarity),
            chunks_retrieved: Some(chunks_retrieved),
            gate_answerable: Some(false),
        });
    }

    // 6. Generation: plain prose, nothing to parse.
    let user_message = format!("{context}{conversation_block}\n\nUser question: {question}");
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

/// Stage 1's input: the question, plus conversation only to resolve what it
/// refers to. Deliberately no wiki context — that is the whole point.
fn build_intent_input(question: &str, conversation: &str) -> String {
    if conversation.is_empty() {
        format!("User message: {question}")
    } else {
        format!("{conversation}\n\nUser message: {question}")
    }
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

/// Sources are page URLs only — see_also died with the GitHub wiki.
/// Deduplicated per page, so three chunks from one page produce one line.
fn format_source_links(chunks: &[&(ChunkRow, f32)]) -> String {
    let mut seen_urls = HashSet::new();
    let mut links = Vec::new();

    for (chunk, _) in chunks {
        if seen_urls.insert(chunk.source_url.clone()) {
            links.push(format!("  {}: <{}>", chunk.page_title, chunk.source_url));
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::ChunkRow;

    fn row(title: &str, url: &str) -> (ChunkRow, f32) {
        (
            ChunkRow {
                page_title: title.into(),
                section: None,
                source_url: url.into(),
                content: "c".into(),
                embedding: vec![],
            },
            0.9,
        )
    }

    #[test]
    fn sources_are_page_urls_deduplicated_per_page() {
        let a = row("Groups", "https://x/wiki/player/groups/");
        let b = row("Groups", "https://x/wiki/player/groups/");
        let c = row("Settings", "https://x/wiki/player/settings/");
        let refs: Vec<&(ChunkRow, f32)> = vec![&a, &b, &c];

        let out = format_source_links(&refs);

        assert_eq!(
            out.matches("groups/").count(),
            1,
            "three chunks, one page, one line"
        );
        assert!(out.contains("Groups: <https://x/wiki/player/groups/>"));
        assert!(out.contains("Settings: <https://x/wiki/player/settings/>"));
        assert!(!out.contains("see_also"));
    }

    #[test]
    fn no_chunks_yields_no_footer() {
        assert_eq!(format_source_links(&[]), "");
    }

    #[test]
    fn gate_input_for_stage_one_carries_no_wiki_context() {
        let input = build_intent_input(
            "How do I join a group?",
            "Recent thread conversation:\nbob: hi",
        );
        assert!(input.contains("How do I join a group?"));
        assert!(
            !input.contains("Context:"),
            "stage 1 must never receive wiki context"
        );
    }

    #[test]
    fn stage_two_context_is_narrower_than_generation_context() {
        let a = row("Groups", "https://x/wiki/player/groups/");
        let b = row("Settings", "https://x/wiki/player/settings/");
        let c = row("Docker", "https://x/wiki/server/docker/");
        let all: Vec<&(ChunkRow, f32)> = vec![&a, &b, &c];

        let gate_ctx = build_context(&all[..1]);
        let gen_ctx = build_context(&all);
        assert!(gate_ctx.len() < gen_ctx.len());
        assert!(!gate_ctx.contains("Docker"));
    }
}
