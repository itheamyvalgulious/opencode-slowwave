// v2 message-shape regression tests (v2.1.2).
//
// Verified live against OpenCode 2.6.6: a user message is
//   { id, time:{created}, text:"...", files:[], type:"user" }        (flat)
// while an assistant message is
//   { id, type:"assistant", content:[{type:"text",text:"..."}] }
// Reading only "content" dropped every user turn: DREAM consolidated an
// assistant-only transcript and the passive-retrieval query was always "".
import { describe, expect, test } from "bun:test"
import { messageText } from "../src/core.ts"

describe("messageText", () => {
  test("reads the flat user shape", () => {
    expect(messageText({ type: "user", text: "restart the sidecar first", files: [], time: { created: 1 } })).toBe(
      "restart the sidecar first",
    )
  })

  test("reads the assistant content-array shape", () => {
    expect(
      messageText({ type: "assistant", content: [{ type: "text", text: "done" }, { type: "tool", id: "x" }] }),
    ).toBe("done")
  })

  test("joins multiple text parts and ignores non-text parts", () => {
    expect(
      messageText({
        type: "assistant",
        content: [
          { type: "text", text: "first" },
          { type: "reasoning", text: "ignored" },
          { type: "text", text: "second" },
        ],
      }),
    ).toBe("first\nsecond")
  })

  test("prefers the flat text when both shapes are present", () => {
    expect(messageText({ type: "user", text: "authoritative", content: [{ type: "text", text: "stale" }] })).toBe(
      "authoritative",
    )
  })

  test("is safe on empty, null and malformed messages", () => {
    for (const value of [undefined, null, {}, { text: "" }, { content: [] }, { text: 42 }, { content: "nope" }]) {
      expect(messageText(value)).toBe("")
    }
  })

  test("trims surrounding whitespace on both shapes", () => {
    expect(messageText({ type: "user", text: "  padded  " })).toBe("padded")
    expect(messageText({ type: "assistant", content: [{ type: "text", text: "  padded  " }] })).toBe("padded")
  })
})
