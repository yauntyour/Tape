#ifndef __TAPE_TEXT_CHAT_HPP__
#define __TAPE_TEXT_CHAT_HPP__
// ============================================================================
// text/chat.hpp — chat templates for Tape, rendered by the native Jinja engine.
//
//   ChatMessage            role/content (string or multimodal content parts),
//                          optional reasoning_content
//   ChatRenderOptions      add_generation_prompt / enable_thinking /
//                          add_vision_id / extra template variables
//   ChatTemplate           load a template from tokenizer_config.json (or a
//                          raw string / file), render messages; ::qwen35()
//                          embeds the Qwen3.5 chat_template for zero-config use
//   qwen_image_block()     <|vision_start|> + n * <|image_pad|> + <|vision_end|>
//   render_qwen_chat()     convenience wrapper around ChatTemplate::qwen35()
//
// Rendering uses text/jinja.hpp with trim_blocks + lstrip_blocks, the same
// Jinja Environment defaults HuggingFace transformers uses for chat templates.
// ============================================================================

#include "jinja.hpp"
#include "qwen35_template.hpp"
#include "../Tape.hpp"

#include <fstream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace Tape::text
{

struct ChatContentPart
{
    std::string type = "text"; // "text" | "image" | "video"
    std::string text;          // used when type == "text"
};

struct ChatMessage
{
    std::string role; // "system" | "user" | "assistant" | "tool"
    std::string content;
    std::optional<std::string> reasoning_content;
    // When non-empty, the template sees `content` as a list of content parts
    // ({"type":"text","text":...} / {"type":"image"} / {"type":"video"}).
    std::vector<ChatContentPart> content_parts;
};

struct ChatRenderOptions
{
    bool add_generation_prompt = true;
    std::optional<bool> enable_thinking; // undefined unless set (Jinja is defined)
    bool add_vision_id = false;
    std::vector<std::pair<std::string, jinja::Value>> extra;
};
using QwenChatOptions = ChatRenderOptions;

// One visual block: <|vision_start|> + n_tokens * <|image_pad|> + <|vision_end|>\n + text.
inline std::string qwen_image_block(int n_tokens, const std::string &text_after = {},
                                    const std::string &pad_token = "<|image_pad|>",
                                    const std::string &vision_start = "<|vision_start|>",
                                    const std::string &vision_end = "<|vision_end|>")
{
    if (n_tokens < 0) throw std::invalid_argument("qwen_image_block: negative token count");
    std::string s = vision_start;
    for (int i = 0; i < n_tokens; ++i) s += pad_token;
    s += vision_end;
    s += '\n';
    s += text_after;
    return s;
}

namespace detail
{
    inline jinja::Value message_to_value(const ChatMessage &m)
    {
        using jinja::Value;
        std::vector<std::pair<std::string, Value>> fields;
        fields.emplace_back("role", Value::string(m.role));
        if (m.content_parts.empty())
        {
            fields.emplace_back("content", Value::string(m.content));
        }
        else
        {
            std::vector<Value> parts;
            parts.reserve(m.content_parts.size());
            for (const auto &p : m.content_parts)
            {
                std::vector<std::pair<std::string, Value>> pf;
                pf.emplace_back("type", Value::string(p.type));
                if (p.type == "text")
                    pf.emplace_back("text", Value::string(p.text));
                else if (p.type == "image")
                    pf.emplace_back("image", Value::string(p.text));
                else if (p.type == "video")
                    pf.emplace_back("video", Value::string(p.text));
                parts.push_back(Value::object(std::move(pf)));
            }
            fields.emplace_back("content", Value::array(std::move(parts)));
        }
        if (m.reasoning_content)
            fields.emplace_back("reasoning_content", Value::string(*m.reasoning_content));
        // tool_calls intentionally left undefined unless future ChatMessage support lands.
        return Value::object(std::move(fields));
    }
} // namespace detail

class ChatTemplate
{
public:
    ChatTemplate() = default;

    void load_string(const std::string &source, jinja::Template::Options opt)
    {
        tpl_ = std::make_shared<jinja::Template>(source, opt);
    }
    void load_string(const std::string &source)
    {
        load_string(source, jinja::Template::Options{});
    }

    bool load_from_file(const std::string &path, jinja::Template::Options opt)
    {
        std::ifstream f(path, std::ios::binary);
        if (!f.is_open()) return false;
        std::string src((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        load_string(src, opt);
        return true;
    }
    bool load_from_file(const std::string &path) { return load_from_file(path, jinja::Template::Options{}); }

    // Reads `chat_template` from a HuggingFace tokenizer_config.json.
    // Accepts either a string or an array of {name, template} entries.
    bool load_from_tokenizer_config(const std::string &path)
    {
        std::ifstream f(path, std::ios::binary);
        if (!f.is_open()) return false;
        try
        {
            nlohmann::json j;
            f >> j;
            if (!j.is_object() || !j.contains("chat_template")) return false;
            std::string tpl;
            const auto &ct = j["chat_template"];
            if (ct.is_string())
            {
                tpl = ct.get<std::string>();
            }
            else if (ct.is_array())
            {
                for (const auto &e : ct)
                {
                    if (e.is_string())
                    {
                        tpl = e.get<std::string>();
                        break;
                    }
                    if (e.is_object() && e.contains("template") && e["template"].is_string())
                    {
                        tpl = e["template"].get<std::string>();
                        break;
                    }
                }
            }
            if (tpl.empty()) return false;
            load_string(tpl);
            return true;
        }
        catch (...)
        {
            return false;
        }
    }

    static ChatTemplate from_string(const std::string &source, jinja::Template::Options opt)
    {
        ChatTemplate t;
        t.load_string(source, opt);
        return t;
    }
    static ChatTemplate from_string(const std::string &source)
    {
        return from_string(source, jinja::Template::Options{});
    }
    static ChatTemplate from_tokenizer_config(const std::string &path)
    {
        ChatTemplate t;
        if (!t.load_from_tokenizer_config(path))
            throw std::runtime_error("ChatTemplate: cannot load chat_template from " + path);
        return t;
    }

    // Embedded Qwen3.5 chat template (verbatim from tokenizer_config.json).
    static const ChatTemplate &qwen35()
    {
        static const ChatTemplate t = [] {
            ChatTemplate c;
            c.load_string(kQwen35ChatTemplate);
            return c;
        }();
        return t;
    }

    bool valid() const { return tpl_ != nullptr; }

    std::string render_with_vars(
        const std::unordered_map<std::string, jinja::Value> &vars) const
    {
        if (!tpl_) throw std::runtime_error("ChatTemplate: no template loaded");
        return tpl_->render(vars);
    }

    std::string render(const std::vector<ChatMessage> &messages,
                       const ChatRenderOptions &opt = {}) const
    {
        using jinja::Value;
        std::vector<Value> msgs;
        msgs.reserve(messages.size());
        for (const auto &m : messages) msgs.push_back(detail::message_to_value(m));

        std::unordered_map<std::string, Value> vars;
        vars["messages"] = Value::array(std::move(msgs));
        vars["tools"] = Value::undefined();
        vars["add_generation_prompt"] = Value::boolean(opt.add_generation_prompt);
        if (opt.enable_thinking)
            vars["enable_thinking"] = Value::boolean(*opt.enable_thinking);
        vars["add_vision_id"] = Value::boolean(opt.add_vision_id);
        for (const auto &kv : opt.extra) vars[kv.first] = kv.second;
        return render_with_vars(vars);
    }

private:
    std::shared_ptr<jinja::Template> tpl_;
};

// Backwards-compatible convenience: render with the embedded Qwen3.5 template.
inline std::string render_qwen_chat(const std::vector<ChatMessage> &messages,
                                    const ChatRenderOptions &opt = {})
{
    return ChatTemplate::qwen35().render(messages, opt);
}

} // namespace Tape::text

#endif // __TAPE_TEXT_CHAT_HPP__
