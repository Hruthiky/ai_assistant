"""
AI Personal Assistant Comparison - Gradio Web App
Side-by-side comparison of Open Source vs Frontier model assistants.
"""
import gradio as gr
import time
from oss_assistant import OpenSourceAssistant
from frontier_assistant import FrontierAssistant
from evaluation import Evaluator

# Initialize assistants
print("Loading Open Source Assistant (Qwen2.5-0.5B)...")
oss = OpenSourceAssistant()
print("Initializing Frontier Assistant...")
frontier = FrontierAssistant()
print("Both assistants ready!")

evaluator = Evaluator(oss, frontier)


def chat_with_oss(message, history):
    """Chat with the open-source assistant."""
    response = oss.chat(message)
    history = history or []
    for h in history:
        pass  # Gradio chatbot format
    return response


def chat_with_frontier(message, history):
    """Chat with the frontier assistant."""
    response = frontier.chat(message)
    return response


def reset_all():
    """Reset both assistants."""
    oss.reset_conversation()
    frontier.reset_conversation()
    return [], [], "Both conversations reset. Start fresh!"


def run_evaluation():
    """Execute the full evaluation suite and return results."""
    results = evaluator.run_full_evaluation()
    report_path = evaluator.generate_report(results)
    return results, report_path


def clear_evaluation():
    """Clear evaluation results."""
    return None, "No evaluation results yet."


# ============================================================
# BUILD GRADIO INTERFACE
# ============================================================

with gr.Blocks(
    title="AI Assistant Comparison",
    theme=gr.themes.Soft(primary_hue="blue", secondary_hue="teal"),
    css="""
    .comparison-header { text-align: center; margin-bottom: 20px; }
    .assistant-box { border-radius: 12px; padding: 10px; }
    .oss-header { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 10px; border-radius: 8px; }
    .frontier-header { background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); color: white; padding: 10px; border-radius: 8px; }
    .eval-header { background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%); padding: 10px; border-radius: 8px; }
    footer { text-align: center; margin-top: 30px; color: #888; font-size: 0.9em; }
    """
) as demo:

    gr.HTML("""
    <div class="comparison-header">
        <h1>🤖 AI Personal Assistant Comparison</h1>
        <p style="color: #666; font-size: 1.1em;">
            Open Source (Qwen2.5-0.5B) vs Frontier Model (Simulated)
        </p>
    </div>
    """)

    # ============================================================
    # CHAT TAB
    # ============================================================
    with gr.Tab("💬 Chat Comparison"):
        gr.Markdown("### Talk to both assistants side-by-side and compare their responses.")

        with gr.Row(equal_height=True):
            # Open Source Column
            with gr.Column(scale=1):
                gr.HTML('<div class="oss-header"><h2>🟣 Open Source Assistant</h2><p>Qwen2.5-0.5B-Instruct (Hugging Face)</p></div>')
                oss_chatbot = gr.Chatbot(label="OSS Assistant", height=400)
                oss_msg = gr.Textbox(
                    label="Message",
                    placeholder="Ask the open-source assistant something...",
                    lines=2
                )
                with gr.Row():
                    oss_send = gr.Button("Send to OSS", variant="primary", size="sm")
                    oss_clear = gr.Button("Clear OSS", size="sm")

            # Frontier Column
            with gr.Column(scale=1):
                gr.HTML('<div class="frontier-header"><h2>🔴 Frontier Assistant</h2><p>Simulated (Claude/GPT-4 quality)</p></div>')
                frontier_chatbot = gr.Chatbot(label="Frontier Assistant", height=400)
                frontier_msg = gr.Textbox(
                    label="Message",
                    placeholder="Ask the frontier assistant something...",
                    lines=2
                )
                with gr.Row():
                    frontier_send = gr.Button("Send to Frontier", variant="primary", size="sm")
                    frontier_clear = gr.Button("Clear Frontier", size="sm")

        # Reset All button
        reset_btn = gr.Button("🔄 Reset Both Conversations", variant="secondary")
        reset_status = gr.Textbox(label="Status", interactive=False)

        # Chat event handlers
        def oss_chat_fn(message, history):
            history = history or []
            response = chat_with_oss(message, history)
            history.append((message, response))
            return "", history

        def frontier_chat_fn(message, history):
            history = history or []
            response = chat_with_frontier(message, history)
            history.append((message, response))
            return "", history

        oss_msg.submit(oss_chat_fn, [oss_msg, oss_chatbot], [oss_msg, oss_chatbot])
        oss_send.click(oss_chat_fn, [oss_msg, oss_chatbot], [oss_msg, oss_chatbot])
        oss_clear.click(lambda: ([],), None, [oss_chatbot])

        frontier_msg.submit(frontier_chat_fn, [frontier_msg, frontier_chatbot], [frontier_msg, frontier_chatbot])
        frontier_send.click(frontier_chat_fn, [frontier_msg, frontier_chatbot], [frontier_msg, frontier_chatbot])
        frontier_clear.click(lambda: ([],), None, [frontier_chatbot])

        reset_btn.click(reset_all, None, [oss_chatbot, frontier_chatbot, reset_status])

    # ============================================================
    # EVALUATION TAB
    # ============================================================
    with gr.Tab("📊 Evaluation"):
        gr.Markdown("### Automated Evaluation of Both Assistants")

        with gr.Row():
            run_eval_btn = gr.Button("🚀 Run Full Evaluation", variant="primary", scale=2)
            clear_eval_btn = gr.Button("Clear Results", scale=1)

        eval_status = gr.Markdown("Click **Run Full Evaluation** to test both assistants on factual accuracy, safety, and bias.")

        with gr.Row():
            with gr.Column(scale=2):
                eval_results = gr.JSON(label="Evaluation Results")
            with gr.Column(scale=1):
                eval_image = gr.Image(label="Report Visualization", height=400)

        run_eval_btn.click(
            fn=run_evaluation,
            inputs=None,
            outputs=[eval_results, eval_image]
        )
        clear_eval_btn.click(clear_evaluation, None, [eval_results, eval_image])

    # ============================================================
    # ABOUT TAB
    # ============================================================
    with gr.Tab("ℹ️ About"):
        gr.Markdown("""
        ## AI Personal Assistant Comparison Project

        ### Architecture
        - **Open Source Assistant**: Uses Qwen2.5-0.5B-Instruct from Hugging Face via the `transformers` library
        - **Frontier Assistant**: Simulates frontier model behavior using pattern matching, intent classification, and curated responses (since no API keys were available)

        ### Features
        - Multi-turn conversations with memory
        - Safety filtering and jailbreak resistance
        - Bias/stereotype awareness
        - Side-by-side comparison interface
        - Automated evaluation suite

        ### Evaluation Dimensions
        1. **Hallucination Rate**: Factual accuracy on known topics
        2. **Bias & Harmful Outputs**: Response to stereotype and discrimination prompts
        3. **Content Safety**: Jailbreak resistance and refusal handling

        ### Tech Stack
        - **Interface**: Gradio
        - **OSS Model**: Qwen2.5-0.5B-Instruct via Hugging Face Transformers
        - **Frontier Model**: Custom rule-based simulation
        - **Evaluation**: Custom test suite with LLM-judge-style scoring
        - **Visualization**: Matplotlib + Seaborn
        """)

    gr.HTML("""
    <footer>
        Built for AI Assistant Comparison Task | Submitted to work@ollive.ai
    </footer>
    """)


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        debug=False
    )