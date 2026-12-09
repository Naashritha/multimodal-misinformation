import { useState, useRef, useEffect } from "react";
import "./index.css";

const STEPS = [
  "Reading the text",
  "Inspecting the image",
  "Checking if they belong together",
];

function App() {
  const [text, setText] = useState("");
  const [image, setImage] = useState(null);
  const [imagePreview, setImagePreview] = useState(null);
  const [result, setResult] = useState(null);
  const [isDragging, setIsDragging] = useState(false);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [step, setStep] = useState(0);
  const [error, setError] = useState("");

  const fileInputRef = useRef(null);
  const resultRef = useRef(null);

  const canAnalyze =
    (text.trim().length > 0 || image) && !isAnalyzing;

  const formatConfidence = (value) => {
    const num = Number(value);

    if (!Number.isFinite(num)) {
      return 0;
    }

    return Math.min(100, Math.max(0, num));
  };

  // --------------------------------------------------
  // IMAGE HANDLING
  // --------------------------------------------------

  const handleImage = (file) => {
    if (!file || !file.type.startsWith("image/")) {
      setError("Please select a valid image file.");
      return;
    }

    setError("");

    if (imagePreview) {
      URL.revokeObjectURL(imagePreview);
    }

    setImage(file);
    setImagePreview(URL.createObjectURL(file));
    setResult(null);
  };

  const removeImage = () => {
    if (imagePreview) {
      URL.revokeObjectURL(imagePreview);
    }

    setImage(null);
    setImagePreview(null);
    setResult(null);
    setError("");

    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragging(false);

    const file = e.dataTransfer.files[0];

    if (file) {
      handleImage(file);
    }
  };

  // Paste an image directly from clipboard
  useEffect(() => {
    const onPaste = (e) => {
      const item = [...(e.clipboardData?.items || [])].find(
        (i) => i.type.startsWith("image/")
      );

      if (item) {
        const file = item.getAsFile();

        if (file) {
          handleImage(file);
        }
      }
    };

    window.addEventListener("paste", onPaste);

    return () => {
      window.removeEventListener("paste", onPaste);
    };
  }, []);

  // --------------------------------------------------
  // ANALYSIS
  // --------------------------------------------------

  const handleAnalyze = async () => {
    if (!canAnalyze) return;

    setResult(null);
    setError("");
    setIsAnalyzing(true);
    setStep(0);

    // --------------------------------------------------
    // IMAGE-ONLY OCR
    // --------------------------------------------------

    if (!text.trim() && image) {
      try {
        const formData = new FormData();

        formData.append("image", image);

        setStep(1);

        const response = await fetch(
          "http://127.0.0.1:8000/ocr",
          {
            method: "POST",
            body: formData,
          }
        );

        if (!response.ok) {
          const errorData = await response
            .json()
            .catch(() => ({}));

          throw new Error(
            errorData?.detail || "OCR analysis failed."
          );
        }

        const data = await response.json();

        if (data.status !== "success") {
          throw new Error(
            "OCR analysis was not completed."
          );
        }

        setResult({
          ocrOnly: true,
          ocrText: data.ocr_text || "",
        });

        setTimeout(() => {
          resultRef.current?.scrollIntoView({
            behavior: "smooth",
            block: "start",
          });
        }, 150);

      } catch (error) {
        setError(
          error.message || "OCR analysis failed."
        );
      } finally {
        setIsAnalyzing(false);
      }

      return;
    }

    // --------------------------------------------------
    // NORMAL ANALYSIS
    // --------------------------------------------------

    try {
      const formData = new FormData();

      formData.append("text", text);

      if (image) {
        formData.append("image", image);
      }

      // Reading text
      setStep(0);

      await new Promise((resolve) =>
        setTimeout(resolve, 300)
      );

      // Inspecting image / send request
      setStep(1);

      const response = await fetch(
        "http://127.0.0.1:8000/analyze",
        {
          method: "POST",
          body: formData,
        }
      );

      if (!response.ok) {
        let message = `Analysis failed (${response.status})`;

        try {
          const errorData = await response.json();

          if (errorData?.detail) {
            message = errorData.detail;
          }
        } catch {
          // Ignore JSON parsing error
        }

        throw new Error(message);
      }

      // Checking relationship between text and image
      setStep(2);

      const data = await response.json();

      if (data.status !== "success") {
        throw new Error(
          "The analysis was not completed successfully."
        );
      }

      const output = String(
        data.result || ""
      ).trim();

 // ==================================================
// FACT VERIFICATION
// ==================================================

const isFactVerification =
  /Fact Verification Claim/i.test(output);

let factData = null;

if (isFactVerification) {
  const cleanOutput = output.replace(/\r/g, "");

  // ------------------------------------------------
  // VERDICT
  // ------------------------------------------------
const verdictMatch = cleanOutput.match(
  /(?:\*\*)?Verdict(?:\*\*)?\s*:\s*(?:\*\*)?(SUPPORTED|REFUTED|UNCERTAIN)(?:\*\*)?/i
);
 const confidenceMatch = cleanOutput.match(
  /Fact Verification[\s\S]*?(?:\*\*)?Confidence(?:\*\*)?\s*:\s*(?:\*\*)?\s*([0-9]+(?:\.[0-9]+)?)/i
);
  
  // ------------------------------------------------
  // CLAIM
  // ------------------------------------------------

  const claimMatch = cleanOutput.match(
    /(?:\*\*)?Fact Verification Claim(?:\*\*)?\s*:\s*(.*?)(?:\r?\n|$)/i
  );

  // ------------------------------------------------
  // EXPLANATION
  // ------------------------------------------------

  const explanationMatch = cleanOutput.match(
    /^[ \t]*(?:\*\*)?Explanation(?:\*\*)?\s*:\s*(.*?)(?=\r?\n[ \t]*-\s*(?:\*\*)?Sources(?:\*\*)?\s*:|\r?\n[ \t]*(?:\*\*)?Sources(?:\*\*)?\s*:|$)/ims
  );

  if (!verdictMatch) {
    console.error(
      "Fact verification response:",
      cleanOutput
    );

    throw new Error(
      "Could not read the fact verification verdict."
    );
  }

  const factVerdict =
    verdictMatch[1].toUpperCase();

  const rawConfidence = confidenceMatch
    ? Number(confidenceMatch[1])
    : 0;

  const factConfidence =
    rawConfidence <= 1
      ? rawConfidence * 100
      : rawConfidence;

  const factClaim = claimMatch
    ? claimMatch[1]
        .replace(/\*+/g, "")
        .trim()
    : text.trim();

  const factExplanation = explanationMatch
    ? explanationMatch[1]
        .replace(/\*+/g, "")
        .trim()
    : "";

  // Store Objective 3 result temporarily.
  // We will combine it with Objectives 1 and 2 below.


    factData = {
    factVerdict,
    factConfidence,
    factClaim,
    factExplanation,
    rawFactResult: cleanOutput,
  };
}
      // ==================================================
      // NORMAL MULTIMODAL ANALYSIS
      // ==================================================

      const normalizedOutput = output
        .replace(/\*+/g, "")
        .replace(/\s+/g, " ")
        .trim();

      // OCR
      const ocrMatch = normalizedOutput.match(
  /Image OCR Text:\s*(.*?)(?=\s*(?:---|Analysis Results|Text-Image Consistency|General Misinformation Prediction|Out-of-Context|$))/i
);

      // General misinformation prediction
      const misinformationMatch =
  normalizedOutput.match(
    /General Misinformation Prediction:\s*(?:Prediction:\s*)?(?:Classified as\s*)?(MISINFORMATION|NON-MISINFORMATION)[\s\S]*?Confidence:\s*~?([\d.]+)%/i
  );

      // Out-of-context prediction
      const oocMatch =
  normalizedOutput.match(
    /Out-of-Context\s*(?:\(OOC\))?\s*Prediction:\s*(?:Prediction:\s*)?(?:Classified as\s*)?(OUT-OF-CONTEXT|IN-CONTEXT)[\s\S]*?Confidence:\s*~?([\d.]+)%/i
  );
      // Text-image consistency
      const consistencyMatch =
        normalizedOutput.match(
          /Text-Image\s+(?:Consistency\s+Score|Cosine\s+Similarity)\s*:\s*([0-9]*\.?[0-9]+)/i
        );

      const visualExplanationMatch = output.match(
        /(?:Exact Event Context Explanation|Visual Context Explanation):\s*([\s\S]*?)(?=\r?\n\s*(?:Exact Event Context Prediction\s*:|#{1,3}\s*Fact Verification\b|Fact Verification Claim\s*:|Image OCR Text\s*:|General Misinformation Prediction\s*:|Out-of-Context\s*:|Text-Image Consistency Score\s*:)|$)/i
      );
      const exactContextMatch = output.match(
        /Exact Event Context Prediction:\s*(IN-CONTEXT|OUT-OF-CONTEXT|UNCERTAIN)/i
      );

      if (!misinformationMatch || !oocMatch) {
  if (factData) {
    setResult({
      ...factData,
      type: "fact",
    });

    setError("");

    setTimeout(() => {
      resultRef.current?.scrollIntoView({
        behavior: "smooth",
        block: "start",
      });
    }, 150);

    return;
  }

  console.error(
    "Backend response could not be parsed:",
    output
  );

  throw new Error(
    "Could not read the prediction returned by the backend."
  );
}

      
const misinformation =
  misinformationMatch[1].toUpperCase();

const misinformationConfidence =
  Number(misinformationMatch[2]);

const outOfContext =
  oocMatch[1].toUpperCase();

const oocConfidence =
  Number(oocMatch[2]);

const consistency =
  consistencyMatch
    ? Number(consistencyMatch[1])
    : null;

// Debug logs — keep them after variable declarations
console.log("GENERAL MISINFORMATION:", misinformation);
console.log("OOC PREDICTION:", outOfContext);
console.log("FACT VERDICT:", factData?.factVerdict);
console.log("EXACT EVENT:", exactContextMatch?.[1]);

      const multimodalData = {
  misinformation,
  outOfContext,
  misinformationConfidence,
  oocConfidence,
  confidence: misinformationConfidence,
  consistency,
  exactEventContext: exactContextMatch
    ? exactContextMatch[1].toUpperCase()
    : "",
  visualContextExplanation: visualExplanationMatch
    ? visualExplanationMatch[1].replace(/\*+/g, "").trim()
    : "",
  ocrText: ocrMatch
    ? ocrMatch[1].trim()
    : "",
};

if (factData) {
  setResult({
    ...multimodalData,
    ...factData,
    type: "combined",
  });
} else {
  setResult({
    ...multimodalData,
    type: "multimodal",
  });
}

      setTimeout(() => {
        resultRef.current?.scrollIntoView({
          behavior: "smooth",
          block: "start",
        });
      }, 150);

    } catch (err) {
      console.error(
        "Analysis error:",
        err
      );

      setError(
        err?.message ||
        "Something went wrong while analyzing the post."
      );

    } finally {
      setIsAnalyzing(false);
    }
  };

  // --------------------------------------------------
  // RESULT STATE
  // --------------------------------------------------

const flagged =
  result?.type !== "fact" &&
  result?.misinformation === "MISINFORMATION";

const outCtx =
  result?.type !== "fact" &&
  result?.outOfContext === "OUT-OF-CONTEXT";

// --------------------------------------------------
// FINAL DECISION
// Fact verification has priority when available.
// --------------------------------------------------

const finalVerdict =
  result?.factVerdict === "REFUTED" ||
  result?.exactEventContext === "OUT-OF-CONTEXT"
    ? "MISINFORMATION"
    : result?.exactEventContext === "UNCERTAIN"
    ? "UNVERIFIED"
    : result?.exactEventContext === "IN-CONTEXT" &&
      result?.factVerdict === "SUPPORTED" &&
      result?.misinformation === "NON-MISINFORMATION"
    ? "NOT MISINFORMATION"
    : result?.misinformation === "MISINFORMATION"
    ? "POTENTIAL MISINFORMATION"
    : "UNVERIFIED";

const finalTone =
  finalVerdict === "MISINFORMATION" ||
  finalVerdict === "POTENTIAL MISINFORMATION"
    ? "bad"
    : finalVerdict === "UNVERIFIED"
    ? "warn"
    : "good";

const verdictTitle =
  `Misinformation status: ${finalVerdict}`;

const verdictNote =
  result?.exactEventContext === "OUT-OF-CONTEXT"
    ? "The image-aware check found a conflict with the specific event in the caption."
    : result?.exactEventContext === "IN-CONTEXT"
    ? result?.factVerdict === "SUPPORTED" &&
      result?.misinformation === "NON-MISINFORMATION"
      ? "The image matches the claimed event, the claim is supported, and the classifier did not flag the post."
      : "The image matches the claimed event, but another analysis did not confirm the post as non-misinformation."
    : result?.exactEventContext === "UNCERTAIN"
    ? `The photo's connection to the specific event described in the caption is unverified. The classifier separately predicts ${result?.misinformation || "an inconclusive result"} (${formatConfidence(result?.misinformationConfidence).toFixed(2)}%).`
    : result?.factVerdict === "REFUTED"
    ? "The factual claim was refuted by the retrieved external evidence."
    : result?.factVerdict === "SUPPORTED"
    ? "The textual claim is supported by retrieved evidence; the image-event connection was not established."
    : result?.factVerdict === "UNCERTAIN"
    ? "The available evidence was insufficient to determine whether the claim is true or false."
    : outCtx
    ? "The model classified the post as out-of-context."
    : flagged
    ? `The multimodal classifier predicts misinformation (${formatConfidence(result?.misinformationConfidence).toFixed(2)}%), but this is a model signal rather than verified evidence.`
    : "The multimodal model classified the post as non-misinformation.";

  // --------------------------------------------------
  // UI
  // --------------------------------------------------

  return (
    <div className="app">

      {/* HEADER */}
      <header className="header">
        <div className="header-inner">

          <div className="logo-mark" aria-hidden="true">
            <svg
              viewBox="0 0 24 24"
              width="22"
              height="22"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              <circle cx="11" cy="11" r="7" />
              <path d="M21 21l-4.3-4.3" />
              <path d="M8 11l2 2 4-4" />
            </svg>
          </div>

          <div>
            <h1>Multimodal Misinformation Detection</h1>
            <p>
              Check whether a post's text and image tell the same story
            </p>
          </div>

        </div>
      </header>

      <main className="main-content">

        {/* INPUT SECTION */}
        <section className="input-section">

          {/* TEXT */}
          <div className="input-column">

            <div className="label-row">

              <label htmlFor="textInput">
                Post text
              </label>

              <span
                className={`character-count ${
                  text.length > 900 ? "warn" : ""
                }`}
              >
                {text.length}/1000
              </span>

            </div>

            <div
              className={`text-box ${
                text ? "has-text" : ""
              }`}
            >

              <textarea
                id="textInput"
                value={text}
                maxLength={1000}
                onChange={(e) => {
                  setText(e.target.value);
                  setResult(null);
                  setError("");
                }}
                placeholder="Paste the social media text here..."
              />

              <div className="text-footer">

                <span className="example-label">
                  Enter text and upload an image to analyze
                </span>

                {text && (
                  <button
                    type="button"
                    className="chip ghost"
                    onClick={() => {
                      setText("");
                      setResult(null);
                    }}
                  >
                    Clear
                  </button>
                )}

                <div
                  className="progress-track"
                  aria-hidden="true"
                >
                  <div
                    className="progress-fill"
                    style={{
                      width: `${text.length / 10}%`,
                    }}
                  />
                </div>

              </div>

            </div>

          </div>

          {/* IMAGE */}
          <div className="input-column">

            <div className="label-row">

              <label htmlFor="imageInput">
                Post image
              </label>

              <span className="character-count">
                Drop, click or paste
              </span>

            </div>

            <div
              className={`image-box ${
                isDragging ? "dragging" : ""
              } ${
                imagePreview ? "has-image" : ""
              } ${
                isAnalyzing ? "scanning" : ""
              }`}

              onDragOver={(e) => {
                e.preventDefault();
                setIsDragging(true);
              }}

              onDragLeave={() => {
                setIsDragging(false);
              }}

              onDrop={handleDrop}

              onClick={() => {
                if (!imagePreview) {
                  fileInputRef.current?.click();
                }
              }}

              role="button"
              tabIndex={0}

              onKeyDown={(e) => {
                if (
                  (e.key === "Enter" ||
                    e.key === " ") &&
                  !imagePreview
                ) {
                  e.preventDefault();
                  fileInputRef.current?.click();
                }
              }}
            >

              {imagePreview ? (

                <div className="preview-container">

                  <img
                    src={imagePreview}
                    alt="Uploaded preview"
                    className="image-preview"
                  />

                  {isAnalyzing && (
                    <div className="scan-line" />
                  )}

                  {!isAnalyzing && (
                    <div className="image-actions">

                      <button
                        type="button"
                        className="change-image"
                        onClick={(e) => {
                          e.stopPropagation();
                          fileInputRef.current?.click();
                        }}
                      >
                        Change
                      </button>

                      <button
                        type="button"
                        className="remove-image"
                        onClick={(e) => {
                          e.stopPropagation();
                          removeImage();
                        }}
                      >
                        Remove
                      </button>

                    </div>
                  )}

                </div>

              ) : (

                <div className="upload-content">

                  <div className="upload-icon-wrapper">

                    <svg
                      width="28"
                      height="28"
                      viewBox="0 0 24 24"
                      fill="none"
                      stroke="currentColor"
                      strokeWidth="1.7"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                    >
                      <path d="M12 16V4" />
                      <path d="M7 9l5-5 5 5" />
                      <path d="M5 20h14" />
                    </svg>

                  </div>

                  <span className="upload-title">
                    Click to upload
                  </span>

                  <small>
                    or drag and drop an image here
                  </small>

                </div>

              )}

              <input
                ref={fileInputRef}
                id="imageInput"
                type="file"
                accept="image/*"
                onChange={(e) => {
                  handleImage(e.target.files[0]);
                }}
              />

            </div>

          </div>

        </section>

        {/* ERROR */}
        {error && (
          <div className="error-message">
            {error}
          </div>
        )}

        {/* ACTION BAR */}
        <div className="analyze-container">

          <p className="hint">
            {isAnalyzing
              ? "Analysing, this takes a few seconds"
              : !text.trim() && !image
              ? "Add post text or upload an image to begin"
              : !text.trim()
              ? "Image-only OCR analysis is available"
              : !image
              ? "Ready to verify a claim"
              : "Ready when you are"}
          </p>

          <button
            className={`analyze-button ${
              isAnalyzing ? "loading" : ""
            }`}
            onClick={handleAnalyze}
            disabled={!canAnalyze}
          >

            {isAnalyzing && (
              <span className="spinner" />
            )}

            {isAnalyzing
              ? "Analysing"
              : "Analyze"}

          </button>

        </div>

        {/* PROGRESS STEPS */}
        {isAnalyzing && (
          <ol
            className="steps"
            aria-live="polite"
          >
            {STEPS.map((s, i) => (
              <li
                key={s}
                className={
                  i < step
                    ? "done"
                    : i === step
                    ? "active"
                    : ""
                }
              >
                <span className="step-dot">
                  {i < step ? "✓" : ""}
                </span>

                {s}
              </li>
            ))}
          </ol>
        )}

        {/* RESULTS */}

        {/* IMAGE-ONLY OCR RESULT */}
        {result && result.ocrOnly && (
          <section
            className="results-section"
            ref={resultRef}
          >
            <div className="result-box ocr-result-box">

              <p className="result-label">
                Image OCR Text
              </p>

              <p className="ocr-text">
                {result.ocrText ||
                  "No text detected in the image."}
              </p>

              <small>
                Text extracted from the uploaded image using OCR.
              </small>

            </div>
          </section>
        )}

        {/* FACT VERIFICATION RESULT */}
       {result &&
  (result.type === "fact" || result.type === "combined") && (
          <section
            className="results-section"
            ref={resultRef}
          >

            <div
              className={`verdict ${
                result.factVerdict === "SUPPORTED"
                  ? "good"
                  : result.factVerdict === "REFUTED"
                  ? "bad"
                  : "warn"
              }`}
            >

              <div className="verdict-text">

                <h2>
                  Fact Verification: {result.factVerdict}
                </h2>

                <p>
                  The claim was checked against retrieved
                  external evidence.
                </p>

              </div>

              <div className="confidence">

                <svg
                  viewBox="0 0 36 36"
                  className="ring"
                >

                  <circle
                    cx="18"
                    cy="18"
                    r="15.9"
                    className="ring-bg"
                  />

                  <circle
                    cx="18"
                    cy="18"
                    r="15.9"
                    className="ring-fg"
                    strokeDasharray={`${formatConfidence(result.factConfidence)} 100`}
                  />

                </svg>

                <div className="confidence-num">

                 {Math.round(formatConfidence(result.factConfidence))}%

                  <small>
                    verification confidence
                  </small>

                </div>

              </div>

            </div>

            <div className="results-grid">

              {/* CLAIM */}
              <div className="result-box">

                <p className="result-label">
                  Fact Verification Claim
                </p>

                <p className="ocr-text">
                  {result.factClaim}
                </p>

              </div>

              {/* VERDICT */}
              <div className="result-box">

                <p className="result-label">
                  Verdict
                </p>

                <p
                  className={`result-value ${
                    result.factVerdict === "SUPPORTED"
                      ? "good"
                      : result.factVerdict === "REFUTED"
                      ? "bad"
                      : "warn"
                  }`}
                >

                  <span className="dot" />

                  {result.factVerdict}

                </p>

                <small>
                  Confidence: {formatConfidence(result.factConfidence).toFixed(2)}%
                </small>

              </div>

              {/* EXPLANATION */}
              <div
                className="result-box"
                style={{
                  gridColumn: "1 / -1",
                }}
              >

                <p className="result-label">
                  Fact-check explanation
                </p>

                <p className="ocr-text">
                  {result.factExplanation ||
                    "No explanation was returned."}
                </p>

                <small>
                  Based on retrieved external evidence.
                </small>
                <small>
                  This checks the written claim; it does not confirm that the uploaded photo was taken at the claimed location.
                </small>

              </div>

            </div>

          </section>
        )}

        {/* NORMAL TEXT + IMAGE RESULT */}
        {result &&
          !result.ocrOnly &&
          result.type !== "fact" && (
          <section
            className="results-section"
            ref={resultRef}
          >

            {/* VERDICT */}
            <div className={`verdict ${finalTone}`}>

              <div className="verdict-text">

                <h2>
                  {verdictTitle}
                </h2>

                <p>
                  {verdictNote}
                </p>

              </div>

              {!result.exactEventContext && (
              <div className="confidence">

                <svg
                  viewBox="0 0 36 36"
                  className="ring"
                >

                  <circle
                    cx="18"
                    cy="18"
                    r="15.9"
                    className="ring-bg"
                  />

                  <circle
                    cx="18"
                    cy="18"
                    r="15.9"
                    className="ring-fg"
                    strokeDasharray={`${formatConfidence(result.confidence)} 100`}
                  />

                </svg>

                <div className="confidence-num">

                  {Math.round(formatConfidence(result.confidence))}%

                  <small>
                    prediction confidence
                  </small>

                </div>

              </div>
              )}

            </div>

            {/* RESULT BOXES */}
            <div className="results-grid">

              {/* OCR RESULT */}
              {result.ocrText && (
                <div className="result-box ocr-result-box">

                  <p className="result-label">
                    Image OCR Text
                  </p>

                  <p className="ocr-text">
                    {result.ocrText}
                  </p>

                  <small>
                    Text extracted from the uploaded image
                  </small>

                </div>
              )}

              {result.visualContextExplanation && (
                <div
                  className="result-box"
                  style={{ gridColumn: "1 / -1" }}
                >
                  <p className="result-label">
                    Why the image and text match or differ
                  </p>
                  <p className="ocr-text">
                    {result.visualContextExplanation}
                  </p>
                </div>
              )}

              {/* CONTEXT */}
              <div className="result-box">

                <p className="result-label">
                  Does this photo match the claimed place/event?
                </p>

                <p
                  className={`result-value ${
                    result.exactEventContext === "OUT-OF-CONTEXT"
                      ? "bad"
                      : result.exactEventContext === "UNCERTAIN" || !result.exactEventContext
                      ? "warn"
                      : "good"
                  }`}
                >

                  <span className="dot" />

                  {result.exactEventContext === "IN-CONTEXT"
                    ? "YES — IN-CONTEXT"
                    : result.exactEventContext === "OUT-OF-CONTEXT"
                    ? "NO — OUT-OF-CONTEXT"
                    : "UNVERIFIED"}

                </p>

                <small>
                  {result.exactEventContext
                    ? `Image-aware assessment. Separate ML context classifier: ${result.outOfContext} (${formatConfidence(result.oocConfidence).toFixed(2)}%).`
                    : `The specific photo-to-location/event link was not assessed. ML context classifier signal: ${result.outOfContext} (${formatConfidence(result.oocConfidence).toFixed(2)}%).`}
                </small>

              </div>

              {/* GENERAL MISINFORMATION CLASSIFIER */}
              <div className="result-box">

                <p className="result-label">
                  Model's misinformation prediction
                </p>

                <p
                  className={`result-value ${
                    result.misinformation === "MISINFORMATION" ? "bad" : "good"
                  }`}
                >

                  <span className="dot" />

                  {result.misinformation}

                </p>

                <small>
                  Classifier confidence: {formatConfidence(result.misinformationConfidence).toFixed(2)}%. This is a model prediction, not a verified fact.
                </small>

              </div>

              {/* TEXT-IMAGE CONSISTENCY */}
              <div className="result-box">

                <p className="result-label">
                  Text–Image Consistency
                </p>

                <p className="result-value good">

                  <span className="dot" />

                  {result.consistency !== null
                    ? result.consistency.toFixed(4)
                    : "—"}

                </p>

                <small>	
                  Semantic alignment score
                </small>

              </div>

            </div>

          </section>
        )}

      </main>
    </div>
  );
}

export default App;