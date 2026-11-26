// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use vllm_tokenizer::DecodedText;
use winnow::ascii::multispace0 as ws0;
use winnow::combinator::{alt, eof, repeat, seq, terminated};
use winnow::prelude::*;
use winnow::stream::Partial;
use winnow::token::{literal, rest, take_until, take_while};

use super::parameters::ToolSchemas;
use super::utils::{MarkerScanState, parse_buffered_event, safe_text_len_mul, take_until_marker};
use super::{JsonStyle, Result, ToolCallDelta, ToolParserError, ToolParserOutput};
use crate::tool::Tool;

mod glm45_moe;
mod glm47_moe;

pub use glm45_moe::Glm45MoeToolParser;
pub use glm47_moe::Glm47MoeToolParser;

const TOOL_CALL_START: &str = "<tool_call>";
const FRAMED_TOOL_CALL_START: &str = "\n<tool_call>";
const TOOL_CALL_END: &str = "</tool_call>";
const ARG_KEY_START: &str = "<arg_key>";
const ARG_KEY_END: &str = "</arg_key>";
const ARG_VALUE_START: &str = "<arg_value>";
const ARG_VALUE_END: &str = "</arg_value>";
const INVOKE_START: &str = "<invoke name=\"";
const INVOKE_END: &str = "</invoke>";
const PARAMETER_START: &str = "<parameter name=\"";
const PARAMETER_END: &str = "</parameter>";

type GlmInput<'i> = Partial<&'i str>;

#[derive(Debug, Clone, PartialEq, Eq)]
enum GlmMode {
    Text,
    ToolCall { tool_call_end_scan: MarkerScanState },
    AfterToolCall,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Separator {
    /// GLM-4.5/4.6 format: function name must end at a newline before
    /// arguments.
    Newline,
    /// GLM-4.7 format: function name may end at whitespace or directly before
    /// `<arg_key>`.
    Flexible,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum GlmEvent {
    Text {
        len: usize,
    },
    ToolCallStart,
    ToolCall {
        /// Prose abandoned by a stray start marker, leaked as text so model
        /// output is never silently dropped (issue #60703).
        leaked_prefix: String,
        name: String,
        raw_params: Vec<(String, String)>,
    },
    IgnoredRest,
}

/// Tool parser core for GLM XML-style tool calls.
struct GlmXmlToolParser {
    buffer: String,
    mode: GlmMode,
    emitted_tool_count: usize,
    tool_parameters: ToolSchemas,
    separator: Separator,
}

impl GlmXmlToolParser {
    /// Create a GLM XML tool parser with a function-name separator.
    fn new(tools: &[Tool], separator: Separator) -> Self {
        Self {
            buffer: String::new(),
            mode: GlmMode::Text,
            emitted_tool_count: 0,
            tool_parameters: ToolSchemas::from_tools(tools),
            separator,
        }
    }

    /// Apply one parsed GLM event to parser state and output.
    fn apply_event(&mut self, event: GlmEvent, output: &mut ToolParserOutput) -> Result<()> {
        match event {
            GlmEvent::Text { len: consumed_len } => {
                output.push_text(&self.buffer[..consumed_len]);
            }
            GlmEvent::ToolCallStart => {
                self.mode = GlmMode::ToolCall {
                    tool_call_end_scan: MarkerScanState::default(),
                };
            }
            GlmEvent::ToolCall {
                leaked_prefix,
                name,
                raw_params,
            } => {
                self.mode = GlmMode::AfterToolCall;
                if !leaked_prefix.is_empty() {
                    output.push_text(&leaked_prefix);
                }
                let arguments = self.tool_parameters.convert_params_with_schema(&name, raw_params);
                // The template renders JSON values with Python separators.
                let arguments = JsonStyle::Spaced
                    .to_string(&arguments)
                    .map_err(|error| parsing_failed!("failed to serialize arguments: {}", error))?;

                output.push_call(ToolCallDelta {
                    tool_index: self.emitted_tool_count,
                    name: Some(name),
                    arguments,
                });
                self.emitted_tool_count += 1;
            }
            GlmEvent::IgnoredRest => {}
        }
        Ok(())
    }

    fn reset(&mut self) -> String {
        self.mode = GlmMode::Text;
        self.emitted_tool_count = 0;
        std::mem::take(&mut self.buffer)
    }

    fn parse_into(&mut self, chunk: DecodedText, output: &mut ToolParserOutput) -> Result<()> {
        self.buffer.push_str(&chunk.text);

        while let Some((event, consumed_len)) = parse_buffered_event(&self.buffer, |input| {
            parse_next_glm_event(input, &mut self.mode, self.separator)
        })? {
            self.apply_event(event, output)?;
            self.buffer.drain(..consumed_len);
        }

        Ok(())
    }

    fn finish(&mut self) -> Result<ToolParserOutput> {
        let mut output = ToolParserOutput::default();
        if !self.buffer.is_empty() {
            match self.mode {
                GlmMode::Text => output.push_text(&self.buffer),
                GlmMode::ToolCall { .. } => {
                    return Err(ToolParserError::IncompleteToolCall { parser: "GLM MoE" });
                }
                GlmMode::AfterToolCall => {}
            }
        }
        let _ = self.reset();
        Ok(output)
    }
}

/// Parse a GLM event for the current parser mode.
fn parse_next_glm_event(
    input: &mut GlmInput<'_>,
    mode: &mut GlmMode,
    separator: Separator,
) -> ModalResult<GlmEvent> {
    match mode {
        GlmMode::Text => parse_text_event(input, separator),
        GlmMode::ToolCall { tool_call_end_scan } => {
            tool_call_event(input, separator, tool_call_end_scan)
        }
        GlmMode::AfterToolCall => after_tool_call_event(input),
    }
}

/// Parse a text-mode GLM event.
fn parse_text_event(input: &mut GlmInput<'_>, separator: Separator) -> ModalResult<GlmEvent> {
    let framed_start = match separator {
        Separator::Newline => FRAMED_TOOL_CALL_START,
        Separator::Flexible => TOOL_CALL_START,
    };
    alt((
        literal(framed_start).value(GlmEvent::ToolCallStart),
        tool_call_start_event,
        invoke_call_event,
        |input: &mut GlmInput<'_>| {
            safe_text_len_mul(input, &[framed_start, TOOL_CALL_START, INVOKE_START])
                .map(|len| GlmEvent::Text { len })
        },
    ))
    .parse_next(input)
}

/// Parse a GLM tool-call start marker.
fn tool_call_start_event(input: &mut GlmInput<'_>) -> ModalResult<GlmEvent> {
    literal(TOOL_CALL_START).value(GlmEvent::ToolCallStart).parse_next(input)
}

/// Parse text after a completed GLM tool call.
fn after_tool_call_event(input: &mut GlmInput<'_>) -> ModalResult<GlmEvent> {
    ws0.void().parse_next(input)?;
    alt((tool_call_start_event, ignored_rest_event)).parse_next(input)
}

/// Parse a trailing rest after GLM tool calls.
fn ignored_rest_event(input: &mut GlmInput<'_>) -> ModalResult<GlmEvent> {
    rest.value(GlmEvent::IgnoredRest).parse_next(input)
}

/// Parse a complete GLM tool call.
///
/// A start marker inside the name region (before the first `<arg_key>`) means
/// the outer region was opened by a stray marker in prose (issue #60703): the
/// genuine call starts at the inner marker. This mirrors qwen3's restart
/// transition (#59928); the abandoned prefix leaks as text instead of being
/// dropped, matching the leak-on-unclosed recovery in `vllm-chat`.
fn tool_call_event(
    input: &mut GlmInput<'_>,
    separator: Separator,
    tool_call_end_scan: &mut MarkerScanState,
) -> ModalResult<GlmEvent> {
    let (body,) = seq!(
        take_until_marker(TOOL_CALL_END, tool_call_end_scan),
        _: literal(TOOL_CALL_END),
    )
    .parse_next(input)?;

    let arg_key = body.find(ARG_KEY_START);
    let restart = body
        .match_indices(TOOL_CALL_START)
        .find(|(at, _)| arg_key.is_none_or(|arg_key| *at < arg_key));
    let (leaked_prefix, body) = match restart {
        Some((at, marker)) => (Some(&body[..at]), &body[at + marker.len()..]),
        None => (None, body),
    };
    let (name, raw_params) = parse_tool_call_body(body, separator)?;

    Ok(GlmEvent::ToolCall {
        leaked_prefix: leaked_prefix.unwrap_or_default().to_string(),
        name,
        raw_params,
    })
}

/// Parse a GLM tool-call body into its function name and raw parameters.
fn parse_tool_call_body(
    body: &str,
    separator: Separator,
) -> ModalResult<(String, Vec<(String, String)>)> {
    let mut input = body;
    let (name, raw_params) = match separator {
        Separator::Newline => seq!(
            _: ws0,
            parse_newline_separated_function_name,
            parse_parameters,
            _: ws0,
            _: eof,
        )
        .parse_next(&mut input)?,
        Separator::Flexible => seq!(
            _: ws0,
            parse_flexible_function_name,
            parse_parameters,
            _: ws0,
            _: eof,
        )
        .parse_next(&mut input)?,
    };

    Ok((name.to_string(), raw_params))
}

/// Parse a GLM-4.5 newline-separated function name.
fn parse_newline_separated_function_name<'i>(input: &mut &'i str) -> ModalResult<&'i str> {
    terminated(take_until(1.., "\n"), "\n").map(str::trim).parse_next(input)
}

/// Parse a GLM-4.7 whitespace-or-tag-separated function name.
fn parse_flexible_function_name<'i>(input: &mut &'i str) -> ModalResult<&'i str> {
    terminated(
        take_while(1.., |ch: char| !ch.is_whitespace() && ch != '<'),
        ws0,
    )
    .parse_next(input)
}

/// Parse GLM argument key-value pairs.
fn parse_parameters(input: &mut &str) -> ModalResult<Vec<(String, String)>> {
    repeat(0.., terminated(parse_parameter, ws0)).parse_next(input)
}

/// Parse a GLM argument key-value pair.
fn parse_parameter(input: &mut &str) -> ModalResult<(String, String)> {
    let (key, value) = seq!(
        _: literal(ARG_KEY_START),
        take_until(1.., ARG_KEY_END),
        _: literal(ARG_KEY_END),
        _: ws0,
        _: literal(ARG_VALUE_START),
        take_until(0.., ARG_VALUE_END),
        _: literal(ARG_VALUE_END),
    )
    .parse_next(input)?;

    Ok((key.trim().to_string(), value.to_string()))
}

/// Parse a complete invoke-style tool call leaked as plain text.
///
/// GLM occasionally emits an agent-dialect `<invoke>` block instead of the
/// template's `<tool_call>` region. A complete block is a recoverable call,
/// so it is parsed like one instead of leaking as text, matching the
/// stray-marker recovery philosophy (issue #60703). The body is captured
/// whole before its parameters are parsed: once the open tag is complete the
/// arm either matches or holds for more input, because a backtracking arm
/// behind a stop-set marker would fail the whole stream.
fn invoke_call_event(input: &mut GlmInput<'_>) -> ModalResult<GlmEvent> {
    let (name, body) = seq!(
        _: literal(INVOKE_START),
        take_until(1.., "\""),
        _: literal("\">"),
        take_until(0.., INVOKE_END),
        _: literal(INVOKE_END),
    )
    .parse_next(input)?;

    Ok(GlmEvent::ToolCall {
        leaked_prefix: String::new(),
        name: name.to_string(),
        raw_params: parse_invoke_parameters(body)?,
    })
}

/// Parse invoke-style parameter key-value pairs from a complete body.
fn parse_invoke_parameters(body: &str) -> ModalResult<Vec<(String, String)>> {
    let mut input = body;
    ws0.void().parse_next(&mut input)?;
    repeat(0.., terminated(parse_invoke_parameter, ws0)).parse_next(&mut input)
}

/// Parse an invoke-style parameter key-value pair.
fn parse_invoke_parameter(input: &mut &str) -> ModalResult<(String, String)> {
    let (key, value) = seq!(
        _: literal(PARAMETER_START),
        take_until(1.., "\""),
        _: literal("\">"),
        take_until(0.., PARAMETER_END),
        _: literal(PARAMETER_END),
    )
    .parse_next(input)?;

    Ok((key.trim().to_string(), value.to_string()))
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};
    use thiserror_ext::AsReport;

    use super::{Glm45MoeToolParser, Glm47MoeToolParser};
    use crate::tool::test_utils::{collect_stream, split_by_chars, test_tokenizer, test_tools};
    use crate::tool::{ToolParser, ToolParserTestExt as _};

    fn glm45_tool_call(function_name: &str, params: &[(&str, &str)]) -> String {
        let params = params
            .iter()
            .map(|(name, value)| {
                format!("<arg_key>{name}</arg_key>\n<arg_value>{value}</arg_value>")
            })
            .collect::<Vec<_>>()
            .join("\n");
        format!("<tool_call>{function_name}\n{params}\n</tool_call>")
    }

    #[test]
    fn glm45_parse_complete_without_tool_call_keeps_text() {
        let mut parser = Glm45MoeToolParser::new(&test_tools());
        let output = parser.parse_complete("Hello, world!").unwrap();

        assert_eq!(output.normal_text(), "Hello, world!");
        assert!(output.calls().is_empty());
    }

    #[test]
    fn glm45_parse_complete_extracts_single_tool_call() {
        let mut parser = Glm45MoeToolParser::new(&test_tools());
        let output = format!(
            "Let me search for that.\n{}",
            glm45_tool_call(
                "get_weather",
                &[("city", "Beijing"), ("date", "2024-12-25")]
            )
        );

        let output = parser.parse_complete(&output).unwrap();

        assert_eq!(output.normal_text(), "Let me search for that.");
        assert_eq!(output.calls().len(), 1);
        assert_eq!(output.calls()[0].name.as_deref(), Some("get_weather"));
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({"city": "Beijing", "date": "2024-12-25"})
        );
    }

    #[test]
    fn glm_parse_complete_preserves_string_whitespace() {
        let tools = test_tools();
        let text = glm45_tool_call("get_weather", &[("city", "  Paris \n"), ("days", " 2 ")]);
        for mut parser in [
            Glm45MoeToolParser::create(&tools, test_tokenizer()).unwrap(),
            Glm47MoeToolParser::create(&tools, test_tokenizer()).unwrap(),
        ] {
            let output = parser.parse_complete(&text).unwrap();
            assert_eq!(
                serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
                json!({"city": "  Paris \n", "days": 2})
            );
        }
    }

    #[test]
    fn glm_streaming_preserves_string_whitespace() {
        let tools = test_tools();
        let text = glm45_tool_call("get_weather", &[("city", "  Paris \n"), ("days", " 2 ")]);
        for mut parser in [
            Glm45MoeToolParser::create(&tools, test_tokenizer()).unwrap(),
            Glm47MoeToolParser::create(&tools, test_tokenizer()).unwrap(),
        ] {
            let output = collect_stream(&mut *parser, &split_by_chars(&text, 7));
            assert_eq!(
                serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
                json!({"city": "  Paris \n", "days": 2})
            );
        }
    }

    #[test]
    fn glm45_streaming_extracts_multiple_tool_calls() {
        let mut parser = Glm45MoeToolParser::new(&test_tools());
        let output = format!(
            "{}\n{}",
            glm45_tool_call("get_weather", &[("city", "Shanghai")]),
            glm45_tool_call("add", &[("x", "1"), ("y", "2")])
        );

        let chunks = split_by_chars(&output, 11);
        let output = collect_stream(&mut parser, &chunks);

        assert_eq!(output.normal_text(), "");
        assert_eq!(output.calls().len(), 2);
        assert_eq!(output.calls()[0].name.as_deref(), Some("get_weather"));
        assert_eq!(output.calls()[1].name.as_deref(), Some("add"));
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[1].arguments).unwrap(),
            json!({"x": 1, "y": 2})
        );
    }

    #[test]
    fn glm45_parse_complete_preserves_raw_closing_tag_text_in_arg_value() {
        let mut parser = Glm45MoeToolParser::new(&test_tools());
        let output = parser
            .parse_complete(&glm45_tool_call(
                "get_weather",
                &[
                    ("city", "Paris &lt;/arg_value&gt;&lt;/tool_call&gt;"),
                    ("date", "2026-05-08"),
                ],
            ))
            .unwrap();

        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({
                "city": "Paris &lt;/arg_value&gt;&lt;/tool_call&gt;",
                "date": "2026-05-08",
            })
        );
    }

    #[test]
    fn glm45_streaming_without_tool_call_emits_text_incrementally() {
        let mut parser = Glm45MoeToolParser::new(&test_tools());

        let output = collect_stream(&mut parser, &["hello ", "world"]);

        assert_eq!(output.normal_text(), "hello world");
        assert!(output.calls().is_empty());
    }

    #[test]
    fn glm45_streaming_preserves_prefix_text() {
        let mut parser = Glm45MoeToolParser::new(&test_tools());

        let output = collect_stream(
            &mut parser,
            &[
                "Prefix ",
                &glm45_tool_call("get_weather", &[("city", "Hangzhou")]),
            ],
        );

        assert_eq!(output.normal_text(), "Prefix ");
        assert_eq!(output.calls().len(), 1);
    }

    #[test]
    fn glm45_streaming_handles_start_token_split_across_chunks() {
        let mut parser = Glm45MoeToolParser::new(&test_tools());
        let output = collect_stream(
            &mut parser,
            &[
                "hello <tool",
                "_call>get_weather\n",
                "<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>",
            ],
        );

        assert_eq!(output.normal_text(), "hello ");
        assert_eq!(output.calls().len(), 1);
        assert_eq!(output.calls()[0].name.as_deref(), Some("get_weather"));
    }

    #[test]
    fn glm45_streaming_does_not_emit_incomplete_tool_call() {
        let mut parser = Glm45MoeToolParser::new(&test_tools());

        let output = parser.parse_chunk("<tool_call>get_weather\n<arg_key>city</arg_key>").unwrap();

        assert_eq!(output.normal_text(), "");
        assert!(output.calls().is_empty());
    }

    #[test]
    fn glm45_finish_fails_unclosed_tool_region() {
        let mut parser = Glm45MoeToolParser::new(&test_tools());

        parser.parse_chunk("<tool_call>get_weather\n<arg_key>city</arg_key>").unwrap();
        let error = parser.finish().unwrap_err();

        assert!(error.as_report().to_string().contains("incomplete GLM MoE tool call"));
    }

    #[test]
    fn glm47_finish_fails_unclosed_tool_region() {
        let mut parser = Glm47MoeToolParser::create(&test_tools(), test_tokenizer()).unwrap();

        parser
            .parse_chunk("<tool_call>get_weather <arg_key>city</arg_key><arg_value>Paris")
            .unwrap();
        let error = parser.finish().unwrap_err();

        assert!(error.as_report().to_string().contains("incomplete GLM MoE tool call"));
    }

    #[test]
    fn glm45_finish_fails_unclosed_region_after_accepted_call() {
        let mut parser = Glm45MoeToolParser::new(&test_tools());

        parser
            .parse_chunk(&format!(
                "{}<tool_call>get_weather\n<arg_key>city</arg_key>",
                glm45_tool_call("get_weather", &[("city", "Paris")])
            ))
            .unwrap();
        let error = parser.finish().unwrap_err();

        assert!(error.as_report().to_string().contains("incomplete GLM MoE tool call"));
    }

    #[test]
    fn glm45_finish_fails_unclosed_region_after_content() {
        let mut parser = Glm45MoeToolParser::new(&test_tools());

        parser
            .parse_chunk("Checking the weather. <tool_call>get_weather\n<arg_key>city</arg_key>")
            .unwrap();
        let error = parser.finish().unwrap_err();

        assert!(error.as_report().to_string().contains("incomplete GLM MoE tool call"));
    }

    #[test]
    fn glm45_finish_fails_whitespace_only_unclosed_region() {
        let mut parser = Glm45MoeToolParser::new(&test_tools());

        parser.parse_chunk("<tool_call> ").unwrap();
        let error = parser.finish().unwrap_err();

        assert!(error.as_report().to_string().contains("incomplete GLM MoE tool call"));
    }

    #[test]
    fn glm45_malformed_tool_call_fails_fast() {
        let mut parser = Glm45MoeToolParser::new(&test_tools());

        let error = parser.parse_chunk("<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>").unwrap_err();

        assert!(error.as_report().to_string().contains("tool parser parsing failed"));
    }

    #[test]
    fn glm45_streaming_ignores_trailing_text_after_tool_calls() {
        let mut parser = Glm45MoeToolParser::new(&test_tools());

        let output = collect_stream(
            &mut parser,
            &[&format!(
                "{}<|endoftext|>",
                glm45_tool_call("get_weather", &[("city", "Paris")])
            )],
        );

        assert_eq!(output.normal_text(), "");
        assert_eq!(output.calls().len(), 1);
    }

    // Regression tests for issue #60703: a stray start marker in prose must
    // not swallow the genuine call that follows. Scenario parity with the
    // qwen3 restart (#59928) and the glm47 Python fix (#60842/#60813).

    #[test]
    fn glm45_recovers_call_after_stray_start_marker() {
        let start = concat!("<", "tool_call>");
        let end = concat!("</", "tool_call>");
        let a = concat!("<", "arg_key>");
        let ae = concat!("</", "arg_key>");
        let v = concat!("<", "arg_value>");
        let ve = concat!("</", "arg_value>");
        let text = format!(
            "Fetching the page. I will issue a {start} for it.\n\
             {start}get_weather\n{a}city{ae}{v}Tokyo{ve}{end}"
        );

        let mut parser = Glm45MoeToolParser::new(&test_tools());
        let streamed = collect_stream(&mut parser, &split_by_chars(&text, 13));

        assert_eq!(streamed.calls().len(), 1);
        assert_eq!(streamed.calls()[0].name.as_deref(), Some("get_weather"));
        assert_eq!(
            serde_json::from_str::<Value>(&streamed.calls()[0].arguments).unwrap(),
            json!({"city": "Tokyo"})
        );
        assert!(streamed.normal_text().contains("Fetching the page."));

        let mut parser = Glm45MoeToolParser::new(&test_tools());
        let complete = parser.parse_complete(&text).unwrap();

        assert_eq!(complete.calls().len(), 1);
        assert_eq!(complete.calls()[0].name.as_deref(), Some("get_weather"));
        assert_eq!(
            serde_json::from_str::<Value>(&complete.calls()[0].arguments).unwrap(),
            json!({"city": "Tokyo"})
        );
    }

    #[test]
    fn glm47_recovers_call_after_stray_start_markers() {
        let start = concat!("<", "tool_call>");
        let end = concat!("</", "tool_call>");
        let a = concat!("<", "arg_key>");
        let ae = concat!("</", "arg_key>");
        let v = concat!("<", "arg_value>");
        let ve = concat!("</", "arg_value>");
        let real = format!("{start}get_weather{a}city{ae}{v}Tokyo{ve}{end}");
        let mut parser = Glm47MoeToolParser::new(&test_tools());

        let output = collect_stream(&mut parser, &["text ", start, real.as_str()]);

        assert_eq!(output.calls().len(), 1);
        assert_eq!(output.calls()[0].name.as_deref(), Some("get_weather"));
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({"city": "Tokyo"})
        );
    }

    #[test]
    fn glm45_start_marker_inside_parameter_value_does_not_restart() {
        let start = concat!("<", "tool_call>");
        let end = concat!("</", "tool_call>");
        let a = concat!("<", "arg_key>");
        let ae = concat!("</", "arg_key>");
        let v = concat!("<", "arg_value>");
        let ve = concat!("</", "arg_value>");
        let mut parser = Glm45MoeToolParser::new(&test_tools());

        let text = format!("{start}write_file\n{a}content{ae}{v}Document {start} usage{ve}{end}");
        let output = parser.parse_complete(&text).unwrap();

        assert_eq!(output.calls().len(), 1);
        assert_eq!(output.calls()[0].name.as_deref(), Some("write_file"));
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({"content": format!("Document {start} usage")})
        );
    }

    // Invoke-style recovery: complete `<invoke>` blocks leaked as text are
    // recovered as tool calls instead of reaching the user as prose.

    #[test]
    fn glm_recovers_leaked_invoke_style_tool_call() {
        let invoke_start = concat!("<", "invoke name=\"");
        let invoke_end = concat!("</", "invoke>");
        let param_start = concat!("<", "parameter name=\"");
        let param_end = concat!("</", "parameter>");
        let command = "SR_TENANT_OK=1 uv run --project /home/columbo/source/emcare-case-lane-remediation python -m pytest /home/columbo/source/emcare-case-lane-remediation/tests/ -q 2>&1 | tail -4";
        let text = format!(
            "\n\n{invoke_start}bash\">\n{param_start}command\">{command}{param_end}\n{invoke_end}"
        );
        let tools = test_tools();

        for mut parser in [
            Glm45MoeToolParser::create(&tools, test_tokenizer()).unwrap(),
            Glm47MoeToolParser::create(&tools, test_tokenizer()).unwrap(),
        ] {
            let output = parser.parse_complete(&text).unwrap();

            assert_eq!(output.normal_text(), "\n\n");
            assert_eq!(output.calls().len(), 1);
            assert_eq!(output.calls()[0].name.as_deref(), Some("bash"));
            assert_eq!(
                serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
                json!({"command": command})
            );
        }
    }

    #[test]
    fn glm45_streaming_recovers_leaked_invoke_style_tool_call() {
        let invoke_start = concat!("<", "invoke name=\"");
        let invoke_end = concat!("</", "invoke>");
        let param_start = concat!("<", "parameter name=\"");
        let param_end = concat!("</", "parameter>");
        let command = "SR_TENANT_OK=1 uv run --project /home/columbo/source/emcare-case-lane-remediation python -m pytest /home/columbo/source/emcare-case-lane-remediation/tests/ -q 2>&1 | tail -4";
        let text = format!(
            "\n\n{invoke_start}bash\">\n{param_start}command\">{command}{param_end}\n{invoke_end}"
        );
        let mut parser = Glm45MoeToolParser::new(&test_tools());

        let streamed = collect_stream(&mut parser, &split_by_chars(&text, 13));

        assert_eq!(streamed.normal_text(), "\n\n");
        assert_eq!(streamed.calls().len(), 1);
        assert_eq!(streamed.calls()[0].name.as_deref(), Some("bash"));
        assert_eq!(
            serde_json::from_str::<Value>(&streamed.calls()[0].arguments).unwrap(),
            json!({"command": command})
        );
    }

    #[test]
    fn glm45_invoke_style_unknown_tool_passes_through() {
        let invoke_start = concat!("<", "invoke name=\"");
        let invoke_end = concat!("</", "invoke>");
        let param_start = concat!("<", "parameter name=\"");
        let param_end = concat!("</", "parameter>");
        let text = format!(
            "{invoke_start}no_such_tool\">\n{param_start}city\">Paris{param_end}\n{invoke_end}"
        );
        let mut parser = Glm45MoeToolParser::new(&test_tools());

        let output = parser.parse_complete(&text).unwrap();

        assert_eq!(output.calls().len(), 1);
        assert_eq!(output.calls()[0].name.as_deref(), Some("no_such_tool"));
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({"city": "Paris"})
        );
    }

    #[test]
    fn glm45_finish_leaks_incomplete_invoke_block_as_text() {
        let invoke_start = concat!("<", "invoke name=\"");
        let param_start = concat!("<", "parameter name=\"");
        let param_end = concat!("</", "parameter>");
        let mut parser = Glm45MoeToolParser::new(&test_tools());

        let output = parser
            .parse_chunk(&format!(
                "{invoke_start}bash\">\n{param_start}command\">ls{param_end}\n"
            ))
            .unwrap();

        assert!(output.calls().is_empty());
        let output = parser.finish().unwrap();

        assert!(output.calls().is_empty());
        assert!(output.normal_text().contains(concat!("<", "invoke")));
    }

    #[test]
    fn glm45_recovers_invoke_block_without_parameters() {
        let invoke_start = concat!("<", "invoke name=\"");
        let invoke_end = concat!("</", "invoke>");
        let text = format!("{invoke_start}bash\">abandoned{invoke_end}");
        let mut parser = Glm45MoeToolParser::new(&test_tools());

        let output = parser.parse_complete(&text).unwrap();

        assert_eq!(output.calls().len(), 1);
        assert_eq!(output.calls()[0].name.as_deref(), Some("bash"));
        assert_eq!(output.calls()[0].arguments, "{}");
    }
}
