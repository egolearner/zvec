// Copyright 2025-present the zvec project
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "tokenizer_factory.h"
#include <cstring>
#include <zvec/ailego/encoding/json/mod_json_plus.h>
#include <zvec/ailego/logger/logger.h>
#include "ascii_folding_token_filter.h"
#include "code_token_filter.h"
#include "jieba_tokenizer.h"
#include "ngram_tokenizer.h"
#include "standard_tokenizer.h"
#include "stemmer_token_filter.h"
#include "whitespace_tokenizer.h"

namespace zvec::fts {

Result<TokenizerPipelinePtr> TokenizerFactory::create(
    const FtsIndexParams &params) {
  auto prepared = prepare(params);
  if (!prepared) {
    return tl::make_unexpected(prepared.error());
  }
  return prepared->get();
}

Result<PreparedTokenizerPipeline> TokenizerFactory::prepare(
    const FtsIndexParams &params) {
  // Parse extra_params JSON string into a JsonObject.
  // Empty string is treated as an empty object; malformed JSON fails.
  ailego::JsonObject extra_json;
  if (!params.extra_params.empty()) {
    ailego::JsonValue parsed;
    if (!parsed.parse(params.extra_params.c_str())) {
      return tl::make_unexpected(Status::InvalidArgument(
          "TokenizerFactory: failed to parse extra_params JSON: ",
          params.extra_params));
    }
    if (!parsed.is_object()) {
      return tl::make_unexpected(Status::InvalidArgument(
          "TokenizerFactory: extra_params is not a JSON object: ",
          params.extra_params));
    }
    extra_json = parsed.as_object();
  }

  TokenizerPtr tokenizer;
  std::shared_ptr<JiebaTokenizer> jieba;
  Status status;
  if (params.tokenizer_name == "jieba") {
    jieba = std::make_shared<JiebaTokenizer>();
    status = jieba->configure(extra_json);
    tokenizer = jieba;
  } else {
    status = create_tokenizer(params.tokenizer_name, extra_json, &tokenizer);
  }
  if (!status.ok()) {
    return tl::make_unexpected(std::move(status));
  }

  std::vector<TokenFilterPtr> filters;
  for (const auto &filter_name : params.filters) {
    TokenFilterPtr filter = create_filter(filter_name);
    if (!filter) {
      return tl::make_unexpected(Status::InvalidArgument(
          "TokenizerFactory: unknown filter name: ", filter_name));
    }
    if (!filter->init(extra_json)) {
      return tl::make_unexpected(Status::InvalidArgument(
          "TokenizerFactory: failed to init filter: ", filter_name));
    }
    filters.push_back(std::move(filter));
  }

  auto pipeline = std::make_shared<TokenizerPipeline>(std::move(tokenizer),
                                                      std::move(filters));
  if (jieba && !jieba->is_valid()) {
    return std::async(std::launch::deferred,
                      [jieba, pipeline]() -> Result<TokenizerPipelinePtr> {
                        auto load_status = jieba->load_resources({}, {});
                        if (!load_status.ok()) {
                          return tl::make_unexpected(std::move(load_status));
                        }
                        return pipeline;
                      })
        .share();
  }
  std::promise<Result<TokenizerPipelinePtr>> ready;
  ready.set_value(std::move(pipeline));
  return ready.get_future().share();
}

std::vector<Token> TokenizerPipeline::process(const std::string &text) const {
  std::vector<Token> tokens = tokenizer_->tokenize(text);
  for (const auto &filter : filters_) {
    tokens = filter->filter(std::move(tokens));
  }
  return tokens;
}

Status TokenizerPipeline::analyze_to(std::string_view text,
                                     const TokenSink &sink) const {
  if (filters_.empty()) {
    return tokenizer_->tokenize_to(text, sink);
  }
  if (filters_.size() == 1 &&
      std::strcmp(filters_[0]->name(), "lowercase") == 0) {
    char stack_buf[256];
    std::string heap_buf;
    const auto &lc_filter = filters_[0];
    return tokenizer_->tokenize_to(
        text,
        [&](std::string_view tok, uint32_t offset, uint32_t pos) -> Status {
          bool needs_upper = false;
          bool non_ascii = false;
          for (unsigned char c : tok) {
            if (c >= 0x80) {
              non_ascii = true;
              break;
            }
            if (c >= 'A' && c <= 'Z') {
              needs_upper = true;
            }
          }
          if (!non_ascii) {
            if (!needs_upper) {
              return sink(tok, offset, pos);
            }
            char *dst = stack_buf;
            if (tok.size() > sizeof(stack_buf)) {
              heap_buf.resize(tok.size());
              dst = heap_buf.data();
            }
            for (size_t i = 0; i < tok.size(); ++i) {
              unsigned char c = static_cast<unsigned char>(tok[i]);
              dst[i] = static_cast<char>((c >= 'A' && c <= 'Z') ? (c + 32) : c);
            }
            return sink(std::string_view(dst, tok.size()), offset, pos);
          }
          std::vector<Token> one;
          one.push_back(Token{std::string(tok), offset, pos});
          one = lc_filter->filter(std::move(one));
          for (const auto &out_tok : one) {
            auto s = sink(out_tok.text, out_tok.offset, out_tok.position);
            if (!s.ok()) {
              return s;
            }
          }
          return Status::OK();
        });
  }
  auto tokens = process(std::string(text));
  for (const auto &tok : tokens) {
    auto s = sink(tok.text, tok.offset, tok.position);
    if (!s.ok()) {
      return s;
    }
  }
  return Status::OK();
}

Status TokenizerFactory::create_tokenizer(const std::string &tokenizer_name,
                                          const ailego::JsonObject &extra_json,
                                          TokenizerPtr *tokenizer) {
  if (tokenizer_name.empty() || tokenizer_name == "standard") {
    *tokenizer = std::make_shared<StandardTokenizer>();
  } else if (tokenizer_name == "ngram") {
    *tokenizer = std::make_shared<NGramTokenizer>();
  } else if (tokenizer_name == "whitespace") {
    *tokenizer = std::make_shared<WhitespaceTokenizer>();
  } else {
    return Status::InvalidArgument("TokenizerFactory: unknown tokenizer name: ",
                                   tokenizer_name);
  }

  auto status = (*tokenizer)->init(extra_json);
  if (!status.ok()) {
    tokenizer->reset();
    return status;
  }
  return Status::OK();
}

TokenFilterPtr TokenizerFactory::create_filter(const std::string &filter_name) {
  if (filter_name == "code") {
    return std::make_shared<CodeTokenFilter>();
  } else if (filter_name == "lowercase") {
    return std::make_shared<LowercaseTokenFilter>();
  } else if (filter_name == "ascii_folding") {
    return std::make_shared<AsciiFoldingTokenFilter>();
  } else if (filter_name == "stemmer") {
    // The stemmer filter uses Snowball and defaults to "english" unless
    // extra_params overrides stemmer_lang.
    return std::make_shared<StemmerTokenFilter>();
  }
  LOG_ERROR("[TokenizerFactory] unknown filter name: %s", filter_name.c_str());
  return nullptr;
}

}  // namespace zvec::fts
