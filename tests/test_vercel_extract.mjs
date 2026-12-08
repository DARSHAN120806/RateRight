import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { test } from "node:test";
import handler from "../frontend/api/extract.mjs";

const requireFrontend = createRequire(new URL("../frontend/package.json", import.meta.url));
const { PDFDocument } = requireFrontend("pdf-lib");
const document = await PDFDocument.create();
document.addPage().drawText("Invoice INV001234");
document.addPage().drawText("Final amount payable INR 25000");
const pdf = await document.save();

async function extractWith(t, steps) {
  const previousKey = process.env.GEMINI_API_KEY;
  const previousModel = process.env.GEMINI_MODEL;
  process.env.GEMINI_API_KEY = "test-key";
  process.env.GEMINI_MODEL = "gemini-3.5-flash-lite";
  t.after(() => {
    if (previousKey === undefined) delete process.env.GEMINI_API_KEY;
    else process.env.GEMINI_API_KEY = previousKey;
    if (previousModel === undefined) delete process.env.GEMINI_MODEL;
    else process.env.GEMINI_MODEL = previousModel;
  });

  const attempts = [];
  t.mock.method(globalThis, "fetch", async (url, options) => {
    if (new URL(url).hostname === "rateright-darshan.onrender.com") {
      const fields = JSON.parse(options.body).fields;
      return Response.json({ fields, missing_fields: [], field_issues: {} });
    }
    assert.equal(new URL(url).hostname, "generativelanguage.googleapis.com");
    const data = JSON.parse(options.body).contents[0].parts[1].inlineData;
    assert.equal(data.mimeType, "application/pdf");
    assert.deepEqual(Buffer.from(data.data, "base64"), Buffer.from(pdf));
    attempts.push(performance.now());
    const step = steps.shift();
    assert.ok(step, "Unexpected retry");
    return step();
  });

  const form = new FormData();
  form.append("file", new File([pdf], "invoice.pdf", { type: "application/pdf" }));
  const response = await handler.fetch(new Request("https://example.test/api/extract", { method: "POST", body: form }));
  return { response, data: await response.json(), attempts };
}

function success() {
  return Response.json({ candidates: [{ content: { parts: [{ text: '{"invoice_id":"INV001234","total":25000}' }] } }] });
}

test("backs off after temporary errors and returns the recovered invoice", async t => {
  const { response, data, attempts } = await extractWith(t, [
    () => new Response("temporarily unavailable", { status: 503 }),
    () => new Response(null, { status: 429 }),
    success,
  ]);
  assert.equal(response.status, 200);
  assert.deepEqual([data.fields.invoice_id, data.fields.total], ["INV001234", 25000]);
  assert.equal(attempts.length, 3);
  assert.ok(attempts[1] - attempts[0] >= 950);
  assert.ok(attempts[2] - attempts[1] >= 1950);
});

test("retries a transport timeout", async t => {
  const { response, attempts } = await extractWith(t, [
    () => { throw new DOMException("Timed out", "TimeoutError"); },
    success,
  ]);
  assert.equal(response.status, 200);
  assert.equal(attempts.length, 2);
});

test("does not retry a location error", async t => {
  const { response, data, attempts } = await extractWith(t, [
    () => Response.json({ error: { message: "User location is not supported." } }, { status: 400 }),
  ]);
  assert.equal(response.status, 502);
  assert.match(data.detail, /location/);
  assert.equal(attempts.length, 1);
});

test("honors a Retry-After delay that cannot fit the request budget", async t => {
  const { response, data, attempts } = await extractWith(t, [
    () => new Response(null, { status: 429, headers: { "Retry-After": "60" } }),
  ]);
  assert.equal(response.status, 502);
  assert.match(data.detail, /quota or rate limit/);
  assert.equal(attempts.length, 1);
});
