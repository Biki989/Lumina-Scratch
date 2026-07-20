const BACKEND_URL = "http://127.0.0.1:8000";
let apiStatus = "offline";
let lastGeneratedData = null;
let selectedTokenIndex = null;

// --- DOM ELEMENTS ---
const statusDot = document.getElementById("status-dot");
const statusText = document.getElementById("status-text");
const statusDetails = document.getElementById("status-details");

const tabs = document.querySelectorAll(".tab-btn");
const tabPanes = document.querySelectorAll(".tab-pane");

const tokenizerInput = document.getElementById("tokenizer-input");
const charCountText = document.getElementById("char-count");
const tokenCountText = document.getElementById("token-count");
const tokenVisualizer = document.getElementById("token-visualizer");

const arcSteps = document.querySelectorAll(".flow-step.clickable");
const arcInfoPanel = document.getElementById("arc-info-panel");
const arcInfoContent = document.getElementById("arc-info-content");
const closeInfoBtn = document.getElementById("close-info-btn");

const tempSlider = document.getElementById("param-temp");
const tempVal = document.getElementById("temp-val");
const topkSlider = document.getElementById("param-topk");
const topkVal = document.getElementById("topk-val");
const tokensSlider = document.getElementById("param-tokens");
const tokensVal = document.getElementById("tokens-val");

const promptInput = document.getElementById("prompt-input");
const generateBtn = document.getElementById("generate-btn");
const genSpinner = document.getElementById("gen-spinner");
const generationOutput = document.getElementById("generation-output");

const attnLayerSelect = document.getElementById("attn-layer");
const attnHeadSelect = document.getElementById("attn-head");
const attentionMapContainer = document.getElementById("attention-map-container");

// --- INITIALIZATION ---
document.addEventListener("DOMContentLoaded", () => {
    // 1. Setup Tab Clicking
    tabs.forEach(tab => {
        tab.addEventListener("click", () => {
            tabs.forEach(t => t.classList.remove("active"));
            tabPanes.forEach(p => p.classList.remove("active"));
            
            tab.classList.add("active");
            const activeTabId = tab.getAttribute("data-tab");
            document.getElementById(activeTabId).classList.add("active");
        });
    });

    // 2. Poll API Status
    checkBackendStatus();
    setInterval(checkBackendStatus, 5000);

    // 3. Setup Tokenizer Event Listener
    tokenizerInput.addEventListener("input", handleTokenizerInput);
    
    // Set a default string for initial tokenizer showcase
    tokenizerInput.value = "To be, or not to be, that is the question.";
    handleTokenizerInput();

    // 4. Setup Architecture Step Listeners
    setupArchitectureHandlers();

    // 5. Setup Parameter Sliders listeners
    tempSlider.addEventListener("input", (e) => tempVal.innerText = e.target.value);
    topkSlider.addEventListener("input", (e) => topkVal.innerText = e.target.value);
    tokensSlider.addEventListener("input", (e) => tokensVal.innerText = e.target.value);

    // 6. Setup Generator Click Listener
    generateBtn.addEventListener("click", handleGenerateText);

    // 7. Setup Attention Parameter Listeners (rerenders heatmap when dropdowns change)
    attnLayerSelect.addEventListener("change", updateAttentionHeatmap);
    attnHeadSelect.addEventListener("change", updateAttentionHeatmap);
});

// --- API POLLING ---
async function checkBackendStatus() {
    try {
        const response = await fetch(`${BACKEND_URL}/status`);
        if (response.ok) {
            const data = await response.json();
            apiStatus = data.status;
            
            if (apiStatus === "ready") {
                statusDot.className = "status-dot active";
                statusText.innerText = "System Ready";
                statusText.style.color = "var(--success)";
                statusDetails.innerHTML = `Model: ${data.parameters.toLocaleString()} params | Device: ${data.device.toUpperCase()}<br>Blocks: ${data.layers}L / ${data.heads}H | Context: ${data.block_size} tokens`;
                generateBtn.disabled = false;
            } else {
                statusDot.className = "status-dot ping";
                statusDot.style.backgroundColor = "var(--warning)";
                statusText.innerText = "Model training in progress...";
                statusText.style.color = "var(--warning)";
                statusDetails.innerHTML = data.message || "Model weights are not saved yet.";
                generateBtn.disabled = true;
            }
        }
    } catch (error) {
        apiStatus = "offline";
        statusDot.className = "status-dot ping";
        statusDot.style.backgroundColor = "var(--error)";
        statusText.innerText = "Backend Offline";
        statusText.style.color = "var(--error)";
        statusDetails.innerHTML = "Cannot connect to server at localhost:8000. Run run_server.bat";
        generateBtn.disabled = true;
    }
}

// --- TOKENIZER INTERACTION ---
let tokenizerTimeout = null;
function handleTokenizerInput() {
    clearTimeout(tokenizerTimeout);
    
    const text = tokenizerInput.value;
    charCountText.innerText = text.length;
    
    if (!text.trim()) {
        tokenCountText.innerText = "0";
        tokenVisualizer.innerHTML = `<div class="empty-state">Type in the left box to analyze character-to-token translations.</div>`;
        return;
    }

    // Debounce API call for better performance
    tokenizerTimeout = setTimeout(async () => {
        try {
            const response = await fetch(`${BACKEND_URL}/tokenize`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ text: text })
            });
            
            if (response.ok) {
                const data = await response.json();
                tokenCountText.innerText = data.tokens.length;
                renderTokenBlocks(data.tokens);
            }
        } catch (error) {
            tokenVisualizer.innerHTML = `<div class="empty-state" style="color: var(--error)">Failed to connect to tokenizer API. Make sure FastAPI server is running.</div>`;
        }
    }, 250);
}

function renderTokenBlocks(tokens) {
    tokenVisualizer.innerHTML = "";
    tokens.forEach(tok => {
        const bubble = document.createElement("div");
        bubble.className = "token-bubble";
        bubble.style.backgroundColor = tok.color;
        bubble.style.borderColor = tok.color.replace("0.2", "0.4");
        
        const charSpan = document.createElement("span");
        charSpan.className = "token-char";
        charSpan.innerText = tok.char;
        
        const idSpan = document.createElement("span");
        idSpan.className = "token-id";
        idSpan.innerText = tok.id;
        
        bubble.appendChild(charSpan);
        bubble.appendChild(idSpan);
        tokenVisualizer.appendChild(bubble);
    });
}

// --- ARCHITECTURE GUIDE INTERACTIVE DATA ---
const blockDescriptions = {
    input: {
        title: "Raw Text Input",
        desc: "Neural networks cannot process raw characters directly. The text must first be split into smaller mathematical tokens (like characters or subwords) before being transformed into numbers.",
        formula: "Prompt String $\\rightarrow$ [\"R\", \"O\", \"M\", \"E\", \"O\"]",
        note: "In Lumina-Scratch, we use a custom Character Tokenizer. This maps every single character (letters, spaces, punctuation, newlines) to its own specific vocabulary integer ID."
    },
    tokenizer: {
        title: "The Tokenizer Layer",
        desc: "The tokenizer converts the sequence of text characters into an array of integer Vocabulary IDs using a pre-calculated mapping table built from our training corpus.",
        formula: "X = Tokenizer.encode(\"ROMEO\") = [18, 15, 13, 5, 15]",
        note: "This mapping must be completely lossless so that during generation, we can convert numerical output indices back to characters perfectly using the inverse decoding map."
    },
    embeddings: {
        title: "Embedding Space",
        desc: "Every character integer is looked up in a high-dimensional vector table (Token Embeddings, $W_{te}$). Because self-attention has no innate sense of sequence order, we also add absolute Positional Embeddings ($W_{pe}$) corresponding to each position index to represent word order in space.",
        formula: "E = Embedding(Token) + Embedding(Position)",
        note: "For our tiny LLM, each token ID is represented as a 128-dimensional continuous vector. This allows the model to learn semantically rich relations between characters."
    },
    attention: {
        title: "Causal Self-Attention Layer",
        desc: "This is the core engine of the Transformer. For each token, we project its vector into three representations: Query (Q), Key (K), and Value (V). Q and K interact via a dot product to calculate a similarity matrix (Attention Weights). A Causal Mask is applied to restrict tokens from attending to the future, guaranteeing the autoregressive property. These weights are then used to take a weighted sum of V.",
        formula: "Attention(Q, K, V) = Softmax( (Q * K^T) / sqrt(d_k) + Mask ) * V",
        note: "Our model has 4 self-attention layers, each with 4 heads. This multi-head setup allows different heads to simultaneously learn different semantic relationships (e.g. one head tracks punctuation, one tracks capitalization, one tracks vocabulary prefixes)."
    },
    mlp: {
        title: "Feed-Forward Neural Network (MLP)",
        desc: "After attention mixes information across token positions, the Multi-Layer Perceptron processes each token vector individually. It expands the vector dimension 4-fold to perform non-linear transformations (using GELU activation), and projects it back to the base embedding size.",
        formula: "MLP(x) = GELU(x * W_1 + b_1) * W_2 + b_2",
        note: "This layer acts as a 'factual database' store where the neural network keeps its semantic patterns and character grammatical relationships."
    },
    head: {
        title: "LM Classification Head",
        desc: "At the output of the final Transformer Block, the 128-dimensional hidden representation for the final token goes through a linear projection layer mapping it back to the total vocabulary size. The outputs are raw scores (Logits) for each possible character in the dataset.",
        formula: "Logits = Hidden_States * W_LM^T",
        note: "The weight matrix ($W_{LM}$) is shared directly with the initial input token embedding matrix ($W_{te}$) to decrease parameters and boost generalization."
    },
    output: {
        title: "Softmax Scaling & Text Generation",
        desc: "To choose which character to output next, the raw Logits are scaled by Temperature. We then apply Softmax to transform these scaled values into a probability distribution. Using Top-K sampling, we filter out unlikely options, re-normalize, and draw a random character from the resulting probability distribution.",
        formula: "Probability_i = Softmax(Logits_i / Temp)",
        note: "This process repeats recursively! The selected character is appended to the prompt, and fed back into the model to predict the next character, creating a continuous stream of generated text."
    }
};

function setupArchitectureHandlers() {
    arcSteps.forEach(step => {
        step.addEventListener("click", () => {
            arcSteps.forEach(s => s.classList.remove("active-block"));
            step.classList.add("active-block");
            
            const blockKey = step.getAttribute("data-block");
            const data = blockDescriptions[blockKey];
            
            if (data) {
                arcInfoPanel.classList.remove("hide");
                arcInfoContent.innerHTML = `
                    <div class="arc-details-body">
                        <h3>${data.title}</h3>
                        <p>${data.desc}</p>
                        <div class="math-formula">${data.formula}</div>
                        <p style="font-style: italic; border-left: 2px solid var(--secondary); padding-left: 10px; margin-top: 10px;">
                            <strong>Note:</strong> ${data.note}
                        </p>
                    </div>
                `;
                // Smooth scroll to details panel
                arcInfoPanel.scrollIntoView({ behavior: "smooth", block: "nearest" });
            }
        });
    });

    closeInfoBtn.addEventListener("click", () => {
        arcInfoPanel.classList.add("hide");
        arcSteps.forEach(s => s.classList.remove("active-block"));
    });
}

// --- LIVE GENERATION & ATTENTION VISUALIZER ---
async function handleGenerateText() {
    const prompt = promptInput.value;
    const temp = parseFloat(tempSlider.value);
    const topK = parseInt(topkSlider.value);
    const maxTokens = parseInt(tokensSlider.value);
    
    if (apiStatus !== "ready") {
        alert("The model is not loaded or finished training yet. Please check backend status.");
        return;
    }

    // Disable button, show loader
    generateBtn.disabled = true;
    genSpinner.classList.remove("hide");
    generationOutput.innerHTML = `<div class="empty-state"><span class="spinner"></span> Thinking and generating text...</div>`;
    attentionMapContainer.innerHTML = `<div class="empty-state">Waiting for generation to finish...</div>`;

    try {
        const response = await fetch(`${BACKEND_URL}/generate`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                prompt: prompt,
                max_tokens: maxTokens,
                temperature: temp,
                top_k: topK
            })
        });

        if (response.ok) {
            const data = await response.json();
            lastGeneratedData = data;
            
            // Render the output tokens on screen
            renderOutputTokens(data.tokens);
            
            // Auto-select the very last token to show an initial attention heatmap
            const lastTokenIdx = data.tokens.length - 1;
            selectOutputToken(lastTokenIdx);
        } else {
            generationOutput.innerHTML = `<div class="empty-state" style="color: var(--error)">Error generating text from neural network.</div>`;
        }
    } catch (error) {
        generationOutput.innerHTML = `<div class="empty-state" style="color: var(--error)">Failed to connect to backend server.</div>`;
    } finally {
        generateBtn.disabled = false;
        genSpinner.classList.add("hide");
    }
}

function renderOutputTokens(tokens) {
    generationOutput.innerHTML = "";
    
    tokens.forEach((tok, index) => {
        const span = document.createElement("span");
        span.className = "out-token";
        span.setAttribute("data-index", index);
        
        // Handle whitespaces/newlines for display
        let displayChar = tok.char;
        if (tok.char === "␣") {
            displayChar = " ";
        } else if (tok.char === "↵") {
            displayChar = "\n";
        }
        
        // If it's a newline, append a break after it but keep the span
        if (displayChar === "\n") {
            span.innerText = "↵";
            span.style.color = "rgba(255,255,255,0.15)";
            generationOutput.appendChild(span);
            generationOutput.appendChild(document.createElement("br"));
        } else {
            span.innerText = displayChar;
            generationOutput.appendChild(span);
        }
        
        // Click to analyze attention weights
        span.addEventListener("click", () => {
            selectOutputToken(index);
        });
    });
}

function selectOutputToken(index) {
    selectedTokenIndex = index;
    
    // Highlight active token in output window
    const tokenSpans = generationOutput.querySelectorAll(".out-token");
    tokenSpans.forEach(span => {
        const spanIdx = parseInt(span.getAttribute("data-index"));
        if (spanIdx === index) {
            span.classList.add("selected");
        } else {
            span.classList.remove("selected");
        }
    });

    updateAttentionHeatmap();
}

function updateAttentionHeatmap() {
    if (!lastGeneratedData || selectedTokenIndex === null) {
        return;
    }

    const layer = parseInt(attnLayerSelect.value);
    const headSelection = attnHeadSelect.value;
    
    // Extract full attention scores: shape [Layers, Heads, Seq_len, Seq_len]
    const attentionMatrix = lastGeneratedData.attention;
    const tokens = lastGeneratedData.tokens;
    
    // Validate bounds
    if (selectedTokenIndex >= tokens.length) return;
    
    const layerAttn = attentionMatrix[layer]; // shape: [Heads, Seq_len, Seq_len]
    const numHeads = layerAttn.length;
    
    // Get weights representing what the query token (at selectedTokenIndex) attended to
    // We only care about keys up to the query token (keyIndex <= selectedTokenIndex)
    let weights = new Array(selectedTokenIndex + 1).fill(0);
    
    if (headSelection === "all") {
        // Average weights across all heads
        for (let h = 0; h < numHeads; h++) {
            const headWeights = layerAttn[h][selectedTokenIndex]; // weights for query selectedTokenIndex
            for (let k = 0; k <= selectedTokenIndex; k++) {
                weights[k] += headWeights[k] / numHeads;
            }
        }
    } else {
        // Select specific head
        const headIdx = parseInt(headSelection);
        const headWeights = layerAttn[headIdx][selectedTokenIndex];
        for (let k = 0; k <= selectedTokenIndex; k++) {
            weights[k] = headWeights[k];
        }
    }
    
    // Render heatmap rows
    renderHeatmapRows(tokens.slice(0, selectedTokenIndex + 1), weights);
}

function renderHeatmapRows(attnTokens, weights) {
    attentionMapContainer.innerHTML = "";
    
    if (attnTokens.length === 0) {
        attentionMapContainer.innerHTML = `<div class="empty-state">No context available for this token.</div>`;
        return;
    }

    // Display a short summary header inside container
    const header = document.createElement("div");
    header.style.fontSize = "12px";
    header.style.color = "var(--text-muted)";
    header.style.marginBottom = "10px";
    header.style.borderBottom = "1px solid rgba(255,255,255,0.05)";
    header.style.paddingBottom = "6px";
    header.innerText = `Context tokens paying attention to predict "${attnTokens[attnTokens.length-1].char}" (ID: ${attnTokens[attnTokens.length-1].id}):`;
    attentionMapContainer.appendChild(header);

    // Render list backward (newest token first, similar to looking backward in time)
    for (let i = attnTokens.length - 1; i >= 0; i--) {
        const tok = attnTokens[i];
        const weight = weights[i] || 0;
        const percentage = (weight * 100).toFixed(1);
        
        const row = document.createElement("div");
        row.className = "attn-row";
        
        // Token label
        const tokenLabel = document.createElement("div");
        tokenLabel.className = "attn-token-label";
        
        const charSpan = document.createElement("span");
        charSpan.innerText = tok.char;
        charSpan.style.color = tok.color.replace("0.2", "1.0"); // Make color high contrast
        
        const idxSpan = document.createElement("span");
        idxSpan.style.opacity = "0.3";
        idxSpan.style.fontSize = "10px";
        idxSpan.innerText = tok.id;
        
        tokenLabel.appendChild(charSpan);
        tokenLabel.appendChild(idxSpan);
        
        // Progress bar container
        const barContainer = document.createElement("div");
        barContainer.className = "attn-bar-container";
        
        // Proportional fill bar
        const fillBar = document.createElement("div");
        fillBar.className = "attn-fill-bar";
        fillBar.style.width = `${percentage}%`;
        
        // Dynamic styling: change base hue of bar proportional to active attention weights
        // Higher attention yields a warmer glow
        const glowOpacity = Math.max(0.05, weight * 0.7);
        row.style.background = `rgba(139, 92, 246, ${glowOpacity * 0.15})`;
        fillBar.style.background = `linear-gradient(to right, hsla(${(137.5 * tok.id) % 360}, 85%, 65%, 0.8), var(--secondary))`;
        
        const percentBadge = document.createElement("span");
        percentBadge.className = "attn-percentage-badge";
        percentBadge.innerText = `${percentage}%`;
        
        barContainer.appendChild(fillBar);
        barContainer.appendChild(percentBadge);
        
        row.appendChild(tokenLabel);
        row.appendChild(barContainer);
        
        attentionMapContainer.appendChild(row);
    }
}
