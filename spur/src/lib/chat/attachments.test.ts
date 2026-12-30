import assert from "node:assert/strict";
import { test } from "node:test";
import {
  ensureFileType,
  guessAudioMime,
  guessImageMime,
  guessVideoMime,
  isAllowedFile,
  isAudioFile,
  isImageFile,
  isVideoFile,
} from "./attachments.ts";

function fake(name: string, type: string): File {
  return new File(["x"], name, { type });
}

test("empty MIME still allows images by extension (LAN / drag-drop)", () => {
  const png = fake("shot.png", "");
  assert.equal(isImageFile(png), true);
  assert.equal(isAllowedFile(png), true);
  assert.equal(isAllowedFile(fake("notes.md", "")), true);
  assert.equal(isAllowedFile(fake("photo.JPEG", "application/octet-stream")), true);
});

test("ensureFileType fills image MIME so the decoder will accept the blob", () => {
  const typed = ensureFileType(fake("shot.png", ""));
  assert.equal(typed.type, "image/png");
  assert.equal(ensureFileType(fake("pic.JPG", "")).type, "image/jpeg");
  assert.equal(
    ensureFileType(fake("photo.JPEG", "application/octet-stream")).type,
    "image/jpeg",
  );
  assert.equal(ensureFileType(fake("already.png", "image/png")).type, "image/png");
});

test("guessImageMime covers common photo extensions", () => {
  assert.equal(guessImageMime("a.webp"), "image/webp");
  assert.equal(guessImageMime("a.svg"), "image/svg+xml");
});

test("unknown binaries stay rejected", () => {
  assert.equal(isAllowedFile(fake("payload.bin", "")), false);
  assert.equal(isAllowedFile(fake("doc.docx", "")), false);
});

test("video types are detected by mime and extension", () => {
  assert.equal(isVideoFile(fake("clip.mp4", "video/mp4")), true);
  assert.equal(isVideoFile(fake("clip.mov", "")), true);
  assert.equal(isVideoFile(fake("clip.WEBM", "application/octet-stream")), true);
  assert.equal(isVideoFile(fake("clip.m4v", "")), false);
  assert.equal(isImageFile(fake("clip.mp4", "")), false);
});

test("video acceptance depends on the chat.py backend", () => {
  // node --test has no VITE_CHAT_API and PROD is false -> usesChatPy() is
  // false here, so videos stay rejected (they need the upload endpoint).
  assert.equal(isAllowedFile(fake("clip.mp4", "video/mp4"), ), false);
});

test("guessVideoMime covers the accepted containers", () => {
  assert.equal(guessVideoMime("a.mp4"), "video/mp4");
  assert.equal(guessVideoMime("a.mov"), "video/quicktime");
  assert.equal(guessVideoMime("a.webm"), "video/webm");
  assert.equal(guessVideoMime("a.mkv"), "video/mp4");
});

test("ensureFileType fills video MIME from the extension", () => {
  assert.equal(ensureFileType(fake("clip.mp4", "")).type, "video/mp4");
  assert.equal(ensureFileType(fake("clip.mov", "")).type, "video/quicktime");
  assert.equal(ensureFileType(fake("clip.webm", "")).type, "video/webm");
});

test("audio types are detected by mime and extension", () => {
  assert.equal(isAudioFile(fake("song.mp3", "audio/mpeg")), true);
  assert.equal(isAudioFile(fake("song.flac", "")), true);
  assert.equal(isAudioFile(fake("song.M4A", "application/octet-stream")), true);
  assert.equal(isAudioFile(fake("clip.mp4", "")), false);
  assert.equal(isVideoFile(fake("song.mp3", "")), false);
});

test("audio acceptance depends on the chat.py backend", () => {
  // node --test has no VITE_CHAT_API and PROD is false -> usesChatPy() is
  // false here, so audio stays rejected (it needs the upload endpoint).
  assert.equal(isAllowedFile(fake("song.mp3", "audio/mpeg")), false);
});

test("guessAudioMime covers the accepted containers", () => {
  assert.equal(guessAudioMime("a.mp3"), "audio/mpeg");
  assert.equal(guessAudioMime("a.wav"), "audio/x-wav");
  assert.equal(guessAudioMime("a.flac"), "audio/flac");
  assert.equal(guessAudioMime("a.m4a"), "audio/mp4");
  assert.equal(guessAudioMime("a.opus"), "audio/opus");
  assert.equal(guessAudioMime("a.xyz"), "audio/mpeg");
});

test("ensureFileType fills audio MIME from the extension", () => {
  assert.equal(ensureFileType(fake("song.mp3", "")).type, "audio/mpeg");
  assert.equal(ensureFileType(fake("song.ogg", "")).type, "audio/ogg");
});
