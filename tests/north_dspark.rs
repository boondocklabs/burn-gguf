//! End-to-end parity across a sliding wrap and a CUDA graph recapture.
#![cfg(feature = "cuda")]
use anyhow::Result;
use burn_gguf::{
    DecoderModel, GgufLoader, LoadOptions,
    burn::tensor::Device,
    model::cohere::{NorthMiniCode, dspark::DSpark},
};

#[test]
#[ignore = "requires CUDA, NORTH_GGUF and NORTH_DSPARK"]
fn greedy_matches_graph_across_wrap_and_recapture() -> Result<()> {
    let device = Device::cuda(0);
    let loader = GgufLoader::open(&std::env::var("NORTH_GGUF")?)?;
    let target = NorthMiniCode::load_decoder(&loader, LoadOptions::default(), &device)?;
    let mut companion = DSpark::load(&target, std::env::var("NORTH_DSPARK")?)?;
    let prompt: Vec<_> = (0..4093).map(|i| 1000 + (17 * i) % 12000).collect();
    let limit = 1031;
    let mut reference = target.decoder_session(device, prompt.len() + limit);
    let mut chunks = prompt
        .chunks(target.prefill_chunk_size(prompt.len()))
        .peekable();
    let mut id = loop {
        let chunk = chunks.next().unwrap();
        if chunks.peek().is_none() {
            break reference
                .prefill(chunk)?
                .argmax(2)
                .try_into_scalar::<i64>()? as u32;
        }
        reference.prefill_without_logits(chunk)?;
    };
    let mut expected = vec![id];
    for _ in 1..limit {
        let logits = reference.decode(id)?;
        let mut best = 0;
        for i in 1..logits.len() {
            if logits[i] > logits[best] {
                best = i;
            }
        }
        id = best as u32;
        expected.push(id);
    }
    drop(reference);
    let mut published = Vec::new();
    let partial = companion.generate_with_progress(&prompt, 32, &[], |result| {
        assert!(result.tokens.starts_with(&published));
        published.clone_from(&result.tokens);
        Ok(published.len() < 2)
    })?;
    assert!((2..32).contains(&published.len()));
    assert_eq!(partial.tokens, published);
    assert_eq!(partial.tokens, expected[..published.len()]);
    for (budget, width) in [(256, 2), (257, 4), (limit, 8)] {
        let got = companion.generate(&prompt, budget, &[])?;
        assert_eq!(got.tokens, expected[..budget]);
        assert_eq!(got.verification_width, width);
        assert_eq!(
            got.verification_counts.iter().sum::<usize>(),
            got.verifier_replays
        );
        assert_eq!(got.draft_replays, got.blocks);
        if width == 2 {
            assert_eq!(got.verification_counts[1], got.verifier_replays);
        }
    }
    // The automatic policy requires the full draft. Explicitly disabling
    // it must also retain width two on a request eligible for adaptation.
    for (length, adaptive) in [(3, true), (7, false)] {
        companion.set_adaptive_verification(adaptive);
        companion.set_draft_length(length)?;
        let got = companion.generate(&prompt, 257, &[])?;
        assert_eq!(got.tokens, expected[..257]);
        assert_eq!(got.verification_width, 2);
        assert_eq!(got.verification_counts, [0, got.verifier_replays, 0, 0]);
    }
    companion.set_adaptive_verification(true);
    assert!(companion.set_verification_width(3).is_err());
    assert!(companion.set_draft_length(0).is_err());
    assert!(companion.set_draft_length(8).is_err());
    for (width, length) in [(2, 7), (4, 7), (8, 7), (4, 5), (8, 3), (2, 1)] {
        companion.set_draft_length(length)?;
        companion.set_verification_width(width)?;
        let got = companion.generate(&prompt, limit, &[])?;
        assert_eq!(got.tokens.len(), limit);
        assert_eq!(got.draft_replays, got.blocks);
        assert_eq!(got.verification_width, width);
        assert_eq!(
            got.verification_counts[width.ilog2() as usize],
            got.verifier_replays
        );
        assert!(got.verifier_replays * width >= limit - 1);
        assert!(got.verifier_replays < limit - 1);
        assert_eq!(got.accepted, got.accepted_by_position.iter().sum::<usize>());
        assert!(got.accepted_by_position[length..].iter().all(|&n| n == 0));
        assert!(got.accepted <= got.compared && got.compared <= got.proposed);
        for (i, (&actual, &expected)) in got.tokens.iter().zip(&expected).enumerate() {
            assert_eq!(actual, expected, "width {width} divergence at token {i}");
        }
    }
    Ok(())
}
