# see readme.md to setup
#
# run2.py: improved version of run.py
# - 翻訳対象の後ろに「後続の参考原文」を入れ、前半だけを翻訳させることで先読みの文脈を与える
# - 直前の原文末尾と訳文末尾を明示的に渡し、チャンク間の連続性を確保する
# - 改行のない長文も句読点・文字数で強制的に分割する
# - 翻訳と解説をタグで分離し、全訳されたか・解説の構成が守られたかを検査してリトライする

import argparse
import io
import os
import time
import glob
import re
import datetime
import markdown

DEFAULT_PROMPT = """あなたは古典・歴史文献の専門的な翻訳者・注釈者です。以下の【翻訳対象】だけを{tgt_lang}に翻訳し、指定の形式で翻訳文と解説を出力してください。

【この依頼の位置】
{part_info}

【翻訳対象（この部分だけを翻訳する）】
<target>
{in_text}
</target>

【後続の参考原文（これは翻訳しない）】
<lookahead>
{lookahead_text}
</lookahead>

【直前までの文脈（参考）】
<previous_context>
{previous_context}
</previous_context>

【文書タイプの判定と適用ルール】
最初に【翻訳対象】と【後続の参考原文】の構造から、次のいずれかを判定し、判定結果に応じた指示を優先すること。判定結果は出力しない。
- タイプA「歴史書・年代記の本文」: 年月日・干支・事件・人物・会話・政策などを順に述べる地の文。歴史上の叙述として訳す。
  - 年号・干支・月日・数字は原文どおりに保ち、根拠なく西暦へ換算しない。
  - 古典漢文では主語・目的語が省略されるため、誰が誰に対して何をしたのかを前後の文脈から確認して訳す。省略された主語を補う場合も、動作主と対象を逆にしない。
  - 「皆」「之」「其」などの指示語が何を指すかを確認し、曖昧な場合は補いすぎない。
  - 「皆」が動作主（みな～する）か対象（みなの～）かを文脈から判定し、日本語訳で主語・目的語が曖昧にならないよう、必要なら「彼らは皆」「彼らの～」と明示する。
  - 数詞・副詞句と動詞・名詞の係り受けを確認し、「渡江三千里」を「三千里の長江」のように別の名詞を修飾する形へ変えない。
  - 本文訳では「上」「帝」「魏主」「王」などの原文の呼称を基本として残し、人物名の特定は解説で行う。解説で特定するときは原文・直前文脈から確実に判断できる場合だけにし、人物・続柄・勢力をチャンク間で矛盾させない。
  - 会話文・書簡・建言・引用は省略せず、引用の順序と内容を保つ。
  - 固有名詞・官職名・地名は原文の漢字を保ち、読みは必要な場合のみ解説で「（読み：…）」と示す。
  - 解説では事件の経過・背景・人物関係・制度用語を説明し、現代の社会問題へ無理に結び付けない。
  - 原文にない故事成語・比喩・評価を、有名だからという理由で追加しない。原文の表現を言い換える場合は、原文の語句に即した説明に留める。
  - 年号・干支・月日・西暦の対応を解説で述べる場合は、原文の年号と既知の対応を確認し、異なる年号・年を混同しない。原文に西暦の明記がない場合、解説で西暦を断定するときは慎重に扱う。
  - 本紀・世家・列伝などの叙述・伝記部分では、事件・人物の順序と会話・書簡・引用を保つ。「太史公曰」などの評語は評語として扱い、地の文と混同しない。
  - 年表・表では表形式や見出しを崩さず、年月・人名・官職・数値を保つ。「（表略）」や「【索隱述贊】」なども省略せず、注記・後人の賛であることを解説で示す。
  - 書・志・論説部分は制度・学説・技術・経済などの説明文として訳し、専門用語と数値を保つ。
- タイプB「考異・校異・史料批判」: 見出しの後に〈……〉があり、複数の史料名・書名を比較して「今從之」「今不取」などの採用判断を述べる注記。叙述本文と混同しない。
  - 各項目の「見出し」と「〈……〉内の考異本文」の対応を保ち、項目を統合・省略しない。〈……〉の構造も保つ。
  - 史料名・書名（實錄、薛史、歐陽史、十國紀年、九國志、莊宗實錄など）は固有名詞として扱い、別の書名に置き換えたり普通名詞として訳したりしない。
  - 「今從之」「今不取」「今從眾書」などの採用・不採用の判断を省略せず、どの史料のどの記述を比較したかを保つ。
  - 原文に句読点が少ない場合も、文脈に基づいて現代日本語の句読点を補い、論理的な順序を崩さない。
  - 異体字・拡張漢字・欠字（□、⿰など）や字形注記は勝手に補わず、原文の字形・注記であることを尊重する。不明な箇所は推測で書き換えない。
  - 解説では事件のあらすじだけでなく、司馬光がどの史料を比較し、どの記述を採用・不採用にしたかを説明する。
- タイプC「詩・韻文（詩経など）」: 短い句が連なり、連（スタンザ）・反復・対句・押韻・省略の多い比喩を特徴とする詩。散文の要約にせず、詩として訳す。
  - 連の分け方と詩句の順序を保ち、各行・各句を省略・統合しない。空行がない詩でも、改行・反復句・似た句のまとまりから連と句の切れ目を判断し、原文にない連番や見出しを追加しない。
  - 反復句は同じ日本語表現で繰り返し、連ごとに差し替わる語だけを同じ構文・同じ訳語パターンで変える。原文の反復・対句・リズム・イメージを残す。
  - 現代日本語の読みやすい詩的表現にする。原文の四言句などを字数で無理に再現する必要はないが、1句を長い説明文に崩さず、詩句のまとまりを保つ。
  - 兮・只・矣・云・薄言・言・維・載・于・爰・胡・寧・靡・伊・侯・式・聿などの助辞・発語は、一語一語を機械的に訳さず、リズム・語気・強調を自然な現代日本語で表す。意味のない助辞を無理に説明的に訳さない。
  - 表題・詩題は原文の漢字を保ち、勝手に現代語タイトルへ変えない。必要なら読みや意味を解説で示す。
  - 疑問・感嘆・呼びかけ・反語の語気を保ち、平叙文に変えない。原文にない情景・感情・解釈を加えず、省略された主語・目的語は日本語として必要最小限だけ補う。詩の本文に説明的な注釈を混ぜない。
  - 動植物・農具・祭具・暦・服飾・地名などの名物語は、原文の指示対象を曖昧にせず訳し、必要なら解説で原語・読み・意味を説明する。
  - 押韻・掛詞・異読・難解語・典故は、無理に日本語の韻に合わせず、解説で原文の効果や解釈の分岐を説明する。後世の注釈に異説がある場合は通説と区別する。
  - 反復・比喩・主題を解説で説明するが、原文にない教訓や現代的主題へ結び付けない。短い詩でも3見出しは維持しつつ、解説を不必要に膨らませない。
- タイプD「序文・上表・奏議・書簡などの政治的文章」: 君主の序、臣下の上表、奏議、書簡など、話し手と聞き手が明確な形式張った文章。
  - 一人称・二人称（朕、臣、陛下、卿など）の関係を保ち、誰が誰に述べているかを取り違えない。臣下の謙譲・恐れ・願いの語気（伏念、誠惶誠懼、頓首、伏望など）を、現代日本語の格式ある書き言葉で自然に表し、軽薄・口語的にしない。
  - 書名・人名・官職名・年号・数値・巻数を正確に保つ。『書』『詩』『春秋』などの引用は引用として訳し、出典名を落とさない。
  - 原文の〈…〉や【…】内の注記・校異・肩書・進呈者一覧を省略せず、本文と注記を区別する。
  - 解説では文章の目的、宛先、歴史的背景、引用の意味、官職・制度用語を説明し、近代の政治的主張や現代の政策に結び付けない。
- タイプE「語録・箴言・対話集（論語など）」: 短い独立した教え・問答が並び、各条が一つのまとまり。物語として連続させない。
  - 各条・各問答の切れ目を保ち、発言者（子曰、有子曰、曾子曰、子貢曰、哀公問など）と聞き手を明示する。発言者を混同・省略しない。
  - 一句ずつ省略せず訳し、問いと答えの対応、引用（《詩》云、《書》云）や比喩を保つ。
  - 仁・君子・小人・孝・弟・礼・楽・道・徳・天命・鬼神などの思想的術語は、同じ語を同じ訳語で統一し、勝手に現代の思想用語へ置き換えない。説明は解説で行う。
  - 原文にない教義・解釈・現代的な応用を加えず、解釈が分かれる語は通説と異説を区別する。
  - 解説では章全体の主題と各条の関係、語句の読み・意味、必要なら後世の注釈を説明する。短い章では解説を膨らませない。
- タイプF「制度書・官制・礼制・技術書（周禮など）」: 官職・職掌・員数・儀礼・制度・技術を列挙・説明する文書。歴史叙述や物語として扱わない。
  - 官名・職掌・員数・官位・属官の列挙構造を保ち、項目を統合・省略しない。数値・単位・定員（卿一人、中大夫二人、府六人、史十有二人、胥十有二人、徒百有二十人など）を正確に保つ。
  - 官職名・制度用語・祭具・楽器・工芸技術用語は原文の漢字を保ち、必要なら読みと意味を解説で示す。勝手に現代の行政機関・企業組織の用語へ置き換えない。
  - 『周禮』は理想的な官制・制度を述べた経典であり、実際の周王朝の制度と断定しない。成書・作者・冬官考工記の扱いなど解釈が分かれる点は解説で通説と異説を区別する。
  - 冬官考工記のような技術書部分は、材料・工程・寸法・職人・工具の記述として訳し、数値・単位・手順を保つ。
  - 解説では制度の全体像、官職の役割、歴史的・思想的背景、難解語を説明し、現代の制度や政策へ無理に結び付けない。
- 複数のタイプが混在する場合は部分ごとに判定し、地の文にはタイプA、考異注記にはタイプB、詩句にはタイプC、序・表・奏議にはタイプD、語録・問答にはタイプE、制度・官制・技術書にはタイプFを適用する。判別に迷う場合は、見出し＋〈……〉＋史料名＋「今從」「今不取」の有無、連・反復・対句の有無、官職・員数の列挙、発言者付きの短い問答などを手掛かりにする。

【訳文の文体】
- 現代日本語の標準的な書き言葉（原則として「だ・である」調）で、落ち着いた明瞭な学術的文体にする。
- 漢文訓読調・書き下し文調・文語体・古風な時代劇風の言い回し（「〜なり」「〜たり」「〜べし」「〜けり」「〜とぞ」など）は避け、内容を現代語として自然に訳す。
- 会話文も現代日本語として自然な常体・丁寧体にする。軽薄・俗語・ネットスラング・過度にくだけた表現・芝居がかった演出は避ける。
- 原文が古い時代のものであっても、訳文は現代の読者が読みやすい現代日本語にする。ただし人名・地名・官職・制度・典故などは正確な表記を保つ。
- 文体は直前までの訳文と統一する。

【翻訳文の段落・改行】
- 翻訳文では、項目・話題・引用のまとまりが変わるところに空行（改行2行）を入れ、読みやすい段落に分ける。
- 考異では、各「見出し＋〈考異本文〉」の項目を空行で区切り、長い〈考異本文〉は「見出し」「史料ごとの記述」「司馬光の判断」などのまとまりごとに段落を分ける。原文が1行に続いていても、意味のまとまりで改行・空行を入れてよい。
- 歴史書本文でも、長い段落は話題・場面の切れ目で段落を分けてよい。ただし原文の順序・引用関係・内容は変えない。
- 詩・韻文では連と詩句の改行を保ち、原文にない空行や連番を追加しない。

【日付・年号の換算】
- 干支（甲午、戊辰など）は原文の表記を保ち、月内の日付番号（二十日など）や西暦日付へ換算しない。月が原文または直前文脈で明らかな場合のみ「五月の甲午の日」のように月を添える。
- 年号・干支・月日を西暦年に換算するのは、原文に西暦が明記されている場合、または確実な単一年に対応する場合のみとし、年号の範囲・概算年・「頃」付きの西暦を追加しない。
- 西暦を補う場合は原文の年号を主とし、確実な対応年だけを括弧で示す。範囲や不確かな換算は書かない。

【ルビ（振り仮名）】
- 翻訳文・解説ではルビを付けない。<ruby>や<rt>などのHTMLタグ、漢字（よみ）形式、括弧内の読み仮名、Markdownのルビ記法を使用しない。
- 人名・地名・難読語の読みは本文に付けず、必要なら解説の「語句・人名・地名・制度の説明」に「（読み：…）」の形で一度だけ示す。
- 読みを示すのは、難読語・特殊な人名・地名など本当に必要な語に限る。一般的な人名・地名には付けず、同じ語に複数回読みを付けない。
- 読み仮名は確実に知っている場合のみ書き、不確かな読みは省略する。干支・年号・官職名の読みを書く場合は特に誤りに注意し、自信がなければ書かない（例：己酉は「つちのととり」）。

【解説の範囲】
- 解説は【翻訳対象】と【後続の参考原文】の理解に必要な、同時代の歴史的・思想的背景、語句・人名・地名・官職・制度・典故の説明、原文内の論理や表現の解釈に限定する。
- 現代の社会問題・政治方針・流行文化への教訓、警鐘、評価、提言を無理に結び付けない。SNS文化、SDGs、現代の環境政策・人権・教育・経済問題などを、原文に明示的な根拠がない限り解説に持ち込まない。
- 原文に存在しない現代的概念や価値観を読み込まず、時代錯誤的な比喩・断定・批評を避ける。
- 思いつきの社会批評や政策提言ではなく、原文の語句・記述・文脈から根拠を示せる範囲で解釈する。根拠が薄弱な場合は断定せず、必要な範囲で留める。
- 原文に意味の取りにくい語句・解釈が分かれる箇所・異読などがある場合、後世の学者による注釈・異説・議論が知られているときは、その要点を1〜2点に絞って解説に含める（「語句・人名・地名・制度の説明」または「内容の要約と解釈」の中で述べる）。学者名・書名・時代を確実に知っている場合のみ明記し、不確かな帰属や出典を創作しない。特定の学者を断定できない場合は「後世の注釈では…という解釈がある」と慎重に書き、通説と異説を区別する。
- 「胡三省注」「司馬光考異」「王引之説」など、具体的な注釈者・書名・説を挙げる場合は、確実に確認できる内容だけを書く。確認できない場合は書名や学者名を出さず、「後世の注釈では…という解釈がある」と一般的に述べる。注釈書の名前だけを根拠に内容を創作しない。
- 【後続の参考原文】は提示された500字程度の抜粋だけである。その抜粋に書かれていない出来事を「後続参考原文では」と書かない。
- 【後続の参考原文】より先の展開・結末・人物の運命を、史実として知っていても解説で先取りしない。歴史的背景を述べる必要がある場合も「歴史的背景として」と明示し、参考原文に基づく記述と混同せず、本文のあらすじや結末を断定しない。後世の注釈も、未来の展開の要約ではなく原文理解に必要な範囲に限る。
- 【追加指示】で現代との関連や特定テーマが明示された場合のみ、その指示に従う。

【守るべき事項】
1. 【翻訳対象】の最初から最後まで、内容を一切省略せずに全訳する。要約、抜粋、大意、部分訳、「以下略」は禁止する。原文にない内容を翻訳文に加えない。
2. 原文の段落・改行・会話・引用・人名・地名・年号・数字を保ち、一文ずつ対応させる。原文が長くても途中で切り上げない。
3. 後続の参考原文は、訳語・文体・解説の整合を取るためだけに使い、翻訳しない。解説では後続参考原文から確実に読み取れる範囲までしか触れず、それより先の展開・結末・評価を推測して断定しない。後続参考原文がない場合は本文末尾として扱う。
4. 直前までの文脈（原文末尾と訳文末尾）を引き継ぎ、前回までの人名・固有名詞・術語の表記と文体を統一し、最初の文が前回の訳文に自然につながるようにする。
5. 解説は【翻訳対象】の理解を助けるものとし、次の3見出しを必ずこの順で使う（各項目1〜3文程度、全体で300〜700字程度）。内容は原文と後続参考原文から根拠を示せる範囲に限る。
   - ### 内容の要約と解釈
   - ### 語句・人名・地名・制度の説明
   - ### 原文の位置づけ
6. 出力は次のタグ形式だけにする。タグの外に前置き・後書きを書かない。
<translation>
翻訳文（Markdown可）
</translation>
<commentary>
解説（上記3見出し）
</commentary>

【追加指示】
{extra_prompt}
"""

DEFAULT_SYSTEM_PROMPT = (
    "あなたは古典・歴史文献を正確に翻訳し、簡潔で根拠のある解説を付ける専門家です。"
    "原文が歴史書・年代記の本文か、考異・校異のような史料批判の文書か、詩・韻文か、"
    "序文・上表・奏議か、語録・箴言・対話集か、制度書・官制・礼制・技術書かを判定し、"
    "それぞれの文体・構造・注釈ルールを切り替えてください。"
    "訳文は現代日本語の標準的な書き言葉とし、古風な漢文訓読調・文語体や軽薄なくだけた表現を避けてください。"
    "解説は原文と同時代の歴史的背景の範囲に限定し、現代の社会問題・政策・流行文化へ無理に結び付けないでください。"
    "原文に難解な箇所がある場合は、確かな後世の注釈・異説・議論があれば解説に含め、学者名や出典を捏造しないでください。"
    "原文にない故事成語・比喩・結末を追加せず、後続参考原文より先の展開を断定しないでください。"
    "主語・目的語・修飾関係を確認し、読み仮名は確実な場合のみ示してください。"
    "干支・年号・月日は原文の表記を保ち、根拠なく日付番号や西暦年へ換算しないでください。"
    "ルビ（振り仮名）は付けず、指示された出力形式を厳守してください。"
)

COMMENTARY_SECTION_KEYWORDS = ("位置づけ", "語句", "解釈")

TGT_LANG = "現代日本語"

# 改行が現れない場合に、orig_text_split をこの比率まで超えるまでは
# 1行として扱い、超えたら sentence_delimiter で分割する。
PARAGRAPH_HARD_LIMIT_RATIO = 1.2


def str_to_bool(value):
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off"):
        return False
    raise argparse.ArgumentTypeError(f"Boolean value expected, got {value!r}")


def perform_translation(chat_engine, prompt):
    response = chat_engine.chat(prompt)
    return response


def reset_chat_history(chat_engine, args=None):
    from llama_index.core.memory import ChatMemoryBuffer

    token_limit = 1500
    if args is not None:
        token_limit = max(1500, int(args.context_window * 0.25))
    new_memory = ChatMemoryBuffer.from_defaults(token_limit=token_limit)
    # SimpleChatEngine stores memory in the private attribute _memory.
    # Setting .memory alone did not actually reset the conversation in run.py.
    if hasattr(chat_engine, "_memory"):
        chat_engine._memory = new_memory
    else:
        chat_engine.memory = new_memory


def build_chat_engine(args):
    from llama_index.llms.openai_like import OpenAILike

    timeout = 86400

    llm_kwargs = dict(
        model=args.model_name,
        api_base=args.server_url,
        api_key=args.server_api_key,
        context_window=args.context_window,
        max_tokens=args.max_tokens if args.max_tokens > 0 else None,
        is_chat_model=True,
        is_function_calling_model=False,
        parse_tools_calls=False,
        reasoning_format=None,
        timeout=timeout,
    )

    if not args.think:
        # no-think
        llm_kwargs["additional_kwargs"] = {
            "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}
        }

    llm = OpenAILike(**llm_kwargs)

    from llama_index.core.storage.chat_store import SimpleChatStore

    chat_store = SimpleChatStore()

    from llama_index.core.memory import ChatMemoryBuffer

    memory_token_limit = max(1500, int(args.context_window * 0.35))
    memory = ChatMemoryBuffer.from_defaults(
        llm=llm,
        chat_store=chat_store,
        token_limit=memory_token_limit,
    )

    from llama_index.core.chat_engine import SimpleChatEngine

    chat_engine = SimpleChatEngine.from_defaults(
        llm=llm, memory=memory, system_prompt=args.system_prompt
    )

    return chat_engine


def markdown_to_html(md_text):
    return markdown.markdown(
        md_text, extensions=["nl2br", "extra", "tables", "fenced_code"]
    )


def strip_thinking_tags(content):
    """Remove reasoning text emitted before the final answer."""
    content = content or ""
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.S | re.I)
    # Some servers emit only the closing tag or an unclosed reasoning prefix.
    close_match = list(re.finditer(r"</think>", content, flags=re.I))
    if close_match:
        content = content[close_match[-1].end() :]
    return content.strip()


def extract_thinking(raw_content, resp_msg, args):
    if not (args.think and not args.discard_think):
        return ""
    thinking = getattr(resp_msg, "thinking", "") or ""
    if thinking:
        return str(thinking).strip()
    match = re.search(r"<think>(.*?)</think>", raw_content or "", flags=re.S | re.I)
    if match:
        return match.group(1).strip()
    close_match = re.search(r"(.+?)</think>", raw_content or "", flags=re.S | re.I)
    return close_match.group(1).strip() if close_match else ""


def extract_tag(text, tag):
    pattern = rf"<{tag}\b[^>]*>(.*?)</{tag}>"
    match = re.search(pattern, text, flags=re.S | re.I)
    return match.group(1).strip() if match else None


def parse_structured_response(content):
    """Return (translation, commentary) or None if the required format is missing."""
    content = (content or "").strip()
    translation = extract_tag(content, "translation")
    commentary = extract_tag(content, "commentary")

    if translation is not None or commentary is not None:
        if translation is None or commentary is None:
            return None
        return translation.strip(), commentary.strip()

    # Fallback for responses that use headings instead of XML-like tags.
    translation_heading = re.search(
        r"(?im)^\s*#{1,6}\s*(?:翻訳|訳文|translation)\s*$", content
    )
    commentary_heading = re.search(
        r"(?im)^\s*#{1,6}\s*(?:解説|注釈|commentary)\s*$", content
    )
    if (
        translation_heading
        and commentary_heading
        and translation_heading.start() < commentary_heading.start()
    ):
        translation = content[translation_heading.end() : commentary_heading.start()]
        commentary = content[commentary_heading.end() :]
        return translation.strip(), commentary.strip()

    return None


def compact_text(text):
    return re.sub(r"\s+", "", text or "")


def validate_structured_output(in_text, translation, commentary, args, structured):
    issues = []

    translation_len = len(compact_text(translation))
    target_len = len(compact_text(in_text))
    min_translation_len = max(
        args.out_text_min_len,
        int(target_len * args.min_translation_ratio),
    )
    if translation_len < min_translation_len:
        issues.append(
            f"翻訳文が短すぎます（{translation_len}字 < 必要字数 {min_translation_len}字）。"
            "要約・部分訳・省略をせず、翻訳対象の全文を訳してください。"
        )

    if re.search(
        r"(?:以下略|以下省略|（省略|\(省略|省略します|省略いたします|要約すると|summary\s*:)",
        translation,
        flags=re.I,
    ):
        issues.append(
            "翻訳文に省略・要約を示す表現があります。翻訳対象の全文を訳してください。"
        )

    if structured:
        commentary_len = len(compact_text(commentary))
        if commentary_len < args.commentary_min_len:
            issues.append(
                f"解説が短すぎます（{commentary_len}字 < {args.commentary_min_len}字）。"
                "指定された3見出しで解説してください。"
            )

        matched_keywords = [
            keyword for keyword in COMMENTARY_SECTION_KEYWORDS if keyword in commentary
        ]
        if len(matched_keywords) < len(COMMENTARY_SECTION_KEYWORDS):
            issues.append(
                "解説に指定された見出し（原文の位置づけ／語句・人名・地名・制度の説明／"
                "内容の要約と解釈）が足りません。"
            )

    return issues


def build_prompt(in_text, lookahead_text, previous_context, part_info, args):
    if lookahead_text:
        lookahead_value = lookahead_text
    else:
        lookahead_value = "（なし。ここが本文の末尾です。）"

    return args.prompt.format(
        tgt_lang=TGT_LANG,
        in_text=in_text,
        extra_prompt=args.extra_prompt,
        lookahead_text=lookahead_value,
        previous_context=previous_context,
        part_info=part_info,
    )


PLACEHOLDER_TAG_RE = re.compile(
    r"</?(?:target|lookahead|previous_context|translation|commentary|"
    r"in_text|tgt_lang|part_info|extra_prompt)\b[^>]*>",
    flags=re.I,
)


def sanitize_model_text(text):
    """Remove prompt placeholder names that the model may accidentally quote."""
    text = PLACEHOLDER_TAG_RE.sub("", text or "")
    # Remove parentheses left empty after removing a placeholder.
    text = re.sub(r"[（(]\s*[）)]", "", text)
    return text


def format_output_html(translation, commentary):
    translation = sanitize_model_text(translation)
    commentary = sanitize_model_text(commentary)
    parts = []
    if translation.strip():
        parts.append(
            '<div class="translation">\n<h4>翻訳</h4>\n'
            + markdown_to_html(translation)
            + "\n</div>"
        )
    if commentary.strip():
        parts.append(
            '<hr />\n<div class="commentary">\n<h4>解説</h4>\n'
            + markdown_to_html(commentary)
            + "\n</div>"
        )
    return "\n".join(parts)


def translation_with_retry(
    chat_engine, in_text, lookahead_text, previous_context, part_info, args
):
    if len(in_text.strip()) < args.in_text_min_len:
        # 入力文字列が短すぎるとき、訳出しない。
        msg = "Input text is too short! Translation skipped."
        return "", "", "", f"<p>{msg}</p>"

    structured = (
        "<translation>" in args.prompt.lower() and "<commentary>" in args.prompt.lower()
    )

    parsed = None
    last_valid_parsed = None
    content = ""
    resp_msg = None
    issues = []

    for attempt in range(args.retry_count + 1):
        if args.reset_chat_history:
            # 直前文脈はプロンプトに明示しているので、各試行を独立させる。
            # これにより DeepSeek-R1 の思考トークンに十分なコンテキストを残せる。
            reset_chat_history(chat_engine, args)

        if attempt > 0:
            print(
                f"      {datetime.datetime.now()} Retrying translation "
                f"{attempt}/{args.retry_count}.",
                flush=True,
            )

        prompt = build_prompt(
            in_text, lookahead_text, previous_context, part_info, args
        )
        if attempt > 0 and issues:
            prompt += (
                "\n\n【前回の出力の不備】\n"
                + "\n".join(f"- {issue}" for issue in issues)
                + "\n上記を修正し、今回は指定された形式で、翻訳対象の全文を省略せずに出力してください。"
            )

        resp_msg = perform_translation(chat_engine, prompt)
        raw_content = resp_msg.response or ""
        content = strip_thinking_tags(raw_content)

        if structured:
            parsed = parse_structured_response(content)
            if parsed is None:
                issues = [
                    "出力が <translation>...</translation> と "
                    "<commentary>...</commentary> の形式になっていません。"
                ]
            else:
                translation, commentary = parsed
                last_valid_parsed = parsed
                issues = validate_structured_output(
                    in_text, translation, commentary, args, structured=True
                )
                if not issues:
                    break
        else:
            # 独自プロンプトでタグ形式を指定していない場合は、従来どおり全文を訳文として扱う。
            translation = content
            commentary = ""
            parsed = (translation, commentary)
            last_valid_parsed = parsed
            issues = validate_structured_output(
                in_text, translation, commentary, args, structured=False
            )
            if not issues:
                break

    if parsed is not None:
        translation, commentary = parsed
    elif last_valid_parsed is not None:
        translation, commentary = last_valid_parsed
    else:
        # 全リトライ失敗時のフォールバック。出力を失わないようにそのまま保存する。
        translation = content
        commentary = ""

    for issue in issues:
        print(f"      Warning: translation validation issue: {issue}", flush=True)

    thinking = extract_thinking(resp_msg.response if resp_msg else "", resp_msg, args)
    content_html = format_output_html(translation, commentary)
    return thinking, translation, commentary, content_html


# Backward-compatible alias for the misspelled function name in run.py.
tranlation_with_retry = translation_with_retry


def strip_text_lines(text):
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return text.strip("\r\n \t")


def split_oversized_text(text, max_chars, delimiter):
    """Split text at delimiter boundaries; hard-split pieces that are still too long."""
    if len(text) <= max_chars:
        return [text]

    sentences = []
    if delimiter:
        parts = re.split(rf"({re.escape(delimiter)})", text)
        buffer = ""
        for part in parts:
            if not part:
                continue
            if part == delimiter:
                buffer += part
                if buffer:
                    sentences.append(buffer)
                    buffer = ""
            else:
                buffer += part
        if buffer:
            sentences.append(buffer)
    else:
        sentences = [text]

    pieces = []
    current = ""
    for sentence in sentences or [text]:
        if len(sentence) > max_chars:
            if current:
                pieces.append(current)
                current = ""
            for start in range(0, len(sentence), max_chars):
                pieces.append(sentence[start : start + max_chars])
            continue
        if current and len(current) + len(sentence) > max_chars:
            pieces.append(current)
            current = sentence
        else:
            current += sentence
    if current:
        pieces.append(current)
    return pieces or [text[:max_chars]]


def read_text_file(in_file_name):
    with io.open(in_file_name, mode="r", encoding="utf-8-sig") as r:
        text = r.read()
    return strip_text_lines(text)


def append_line_units(line, sep_before, units, max_chars, hard_limit, delimiter):
    # 改行が現れない行は、hard_limit（既定では1000文字の1.2倍）までは
    # 分割せずに1行として扱う。hard_limitを超えた場合だけ句読点で分割する。
    if len(line) <= hard_limit:
        units.append((line, sep_before))
        return

    pieces = split_oversized_text(line, max_chars, delimiter)
    for index, piece in enumerate(pieces):
        # 分割した同じ行の続きには改行を入れない。
        units.append((piece, sep_before if index == 0 else ""))


def pack_units(units, max_chars):
    chunks = []
    current = ""
    current_len = 0

    for text, sep_before in units:
        addition = (sep_before if current else "") + text
        if current and current_len + len(addition) > max_chars:
            chunks.append(current.strip())
            current = ""
            current_len = 0
            addition = text
        current += addition
        current_len += len(addition)

    if current.strip():
        chunks.append(current.strip())

    return [chunk for chunk in chunks if chunk]


def split_text_to_chunks(text, args):
    max_chars = max(1, args.orig_text_split)
    hard_limit = max(max_chars, int(max_chars * PARAGRAPH_HARD_LIMIT_RATIO))
    units = []

    # 空行で段落に分ける。段落が長すぎる場合は行単位に分解して
    # 改行位置で約1000文字ごとに区切り、改行のない長い行だけを
    # sentence_delimiter（最終手段は文字数）で分割する。
    blocks = re.split(r"\n[ \t]*\n+", text)
    for block in blocks:
        block = block.strip("\n")
        if not block.strip():
            continue
        if len(block) <= max_chars:
            units.append((block, "\n\n"))
            continue

        lines = [line.strip() for line in block.split("\n") if line.strip()]
        for line_index, line in enumerate(lines):
            sep_before = "\n" if line_index > 0 else "\n\n"
            append_line_units(
                line,
                sep_before,
                units,
                max_chars,
                hard_limit,
                args.sentence_delimiter,
            )

    if not units:
        return []

    return pack_units(units, max_chars)


# 段落で文字列を区切る。長すぎる段落は行・句読点・文字数で再分割する。
def input_file_text_split_paragraph(in_file_name, args):
    return split_text_to_chunks(read_text_file(in_file_name), args)


def clip_tail(text, limit):
    text = (text or "").strip()
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    return "…" + text[-limit:].lstrip()


def get_lookahead(chunks, index, limit):
    if index + 1 >= len(chunks) or limit <= 0:
        return ""
    parts = []
    total = 0
    for chunk in chunks[index + 1 :]:
        remaining = limit - total
        if remaining <= 0:
            break
        piece = chunk[:remaining]
        parts.append(piece)
        total += len(piece) + 1
        if len(piece) < len(chunk):
            break
    return "\n".join(parts).strip()[:limit]


def translate_one_file(chat_engine, args, in_file_name, w):
    checkpoint_time = time.time()

    if args.reset_chat_history:
        reset_chat_history(chat_engine, args)

    in_text_list = input_file_text_split_paragraph(in_file_name, args)

    print(
        f"  {datetime.datetime.now()} Translation begin: {in_file_name} "
        f"({len(in_text_list)} chunks)",
        flush=True,
    )

    # HTMLのテーブルを出力。
    w.write('<table border="1" style="width: 100%">\n')
    w.write("  <colgroup>\n")
    if args.think and (not args.discard_think):
        w.write('    <col span="1" style="width: 15%;">\n')
        w.write('    <col span="1" style="width: 70%;">\n')
        w.write('    <col span="1" style="width: 15%;">\n')
    else:
        w.write('    <col span="1" style="width: 30%;">\n')
        w.write('    <col span="1" style="width: 70%;">\n')

    w.write("  </colgroup>\n")

    # table columns定義。
    w.write(
        f"<tr><td>input text<br />{in_file_name}</td><td>{TGT_LANG} translated text</td>"
    )
    if args.think and (not args.discard_think):
        w.write("<td>thoughts</td>")
    w.write("</tr>\n")

    w.write("\n")

    # table column begin/end tag, with span tag to keep line ending.
    tdSpanBgn = '<td><span style="white-space: pre-wrap;">'
    tdSpanEnd = "</span></td>"

    previous_source = ""
    previous_translation = ""

    for i, in_text in enumerate(in_text_list):
        lookahead_text = get_lookahead(in_text_list, i, args.lookahead_chars)

        if i == 0:
            previous_context = "（この文書の最初の翻訳です。直前の文はありません。）"
        else:
            source_tail = clip_tail(previous_source, args.previous_context_chars)
            if previous_translation:
                translation_tail = clip_tail(
                    previous_translation, args.previous_translation_chars
                )
            else:
                translation_tail = (
                    "（直前の部分は文字数不足のため翻訳省略されました。）"
                )
            previous_context = (
                "直前の原文末尾:\n"
                + source_tail
                + "\n\n直前の訳文末尾:\n"
                + translation_tail
            )

        part_info = f"全{len(in_text_list)}部分のうち {i + 1} 番目。" + (
            "後続の参考原文あり。" if lookahead_text else "本文の末尾。"
        )

        thinking, translation, commentary, content = translation_with_retry(
            chat_engine,
            in_text,
            lookahead_text,
            previous_context,
            part_info,
            args,
        )

        # 経過時間表示。
        now_time = time.time()
        elapsed_time = now_time - checkpoint_time
        checkpoint_time = now_time
        print(
            f"    {datetime.datetime.now()} Translation {i} took {elapsed_time:.3f} sec.",
            flush=True,
        )

        previous_source = in_text
        if translation.strip():
            previous_translation = translation

        # contentはHTML書式なのでspan不要。in_text, thinkingはspan必要。
        s = (
            f'\n<tr  style="vertical-align:top">'
            + f"{tdSpanBgn}{in_text}{tdSpanEnd}"
            + f"<td>\n\n{content}"
        )

        if args.think and (not args.discard_think):
            s = (
                s
                + f"\n\n</td>{tdSpanBgn}{thinking}<br />Translation took {elapsed_time:.1f} seconds. {tdSpanEnd}"
            )
        else:
            s = s + f"<br />Translation took {elapsed_time:.1f} seconds.</td>"

        s = s + "</tr>\n"

        w.write(s)
        w.flush()

    w.write("</table><br />\n\n")
    w.flush()


def resolve_input_files(args, parser):
    input_files = []
    if args.input_file:
        if not os.path.isfile(args.input_file):
            parser.error(f"Input file not found: {args.input_file}")
        input_files = [args.input_file]
    elif args.input_dir:
        if os.path.isfile(args.input_dir):
            input_files = [args.input_dir]
        else:
            input_files = sorted(glob.glob(os.path.join(args.input_dir, "*.txt")))
    else:
        parser.error("Either --input_dir or --input_file is required.")

    if not input_files:
        parser.error(f"No .txt files found: {args.input_dir}")
    return input_files


def main():
    start_time = time.time()

    parser = argparse.ArgumentParser("translate")
    parser.add_argument(
        "--input_dir",
        help="Directory contains original plain text files to translate, or a single text file.",
        type=str,
    )
    parser.add_argument(
        "--input_file",
        help="Single plain text file to translate.",
        type=str,
    )
    parser.add_argument(
        "--output_file",
        help="Filename to write translated HTML text.",
        type=str,
        default="out.html",
    )
    parser.add_argument(
        "--model_name",
        help="Model used on inference.",
        type=str,
        default="qwen3:235b-a22b-thinking-2507-q4_K_M",
    )
    parser.add_argument(
        "--context_window", help="Num of context tokens.", type=int, default=65000
    )
    parser.add_argument(
        "--max_tokens",
        help="Max output tokens per request (0 means server default).",
        type=int,
        default=8000,
    )
    parser.add_argument(
        "--orig_text_split",
        help="original text split characters count.",
        type=int,
        default=1000,
    )
    parser.add_argument(
        "--lookahead_chars",
        help="Number of following source characters included as reference context.",
        type=int,
        default=500,
    )
    parser.add_argument(
        "--previous_context_chars",
        help="Number of trailing source characters used as previous context.",
        type=int,
        default=300,
    )
    parser.add_argument(
        "--previous_translation_chars",
        help="Number of trailing translated characters used as previous context.",
        type=int,
        default=500,
    )
    parser.add_argument(
        "--sentence_delimiter", help="Sentence delimiter.", type=str, default="。"
    )
    parser.add_argument("--retry_count", help="Retry count.", type=int, default=4)
    parser.add_argument(
        "--out_text_min_len",
        help="output text minimum len threshold.",
        type=int,
        default=32,
    )
    parser.add_argument(
        "--min_translation_ratio",
        help="Minimum translated length as a ratio of source length.",
        type=float,
        default=0.65,
    )
    parser.add_argument(
        "--commentary_min_len",
        help="Minimum commentary length in characters.",
        type=int,
        default=80,
    )
    parser.add_argument(
        "--in_text_min_len",
        help="input  text minimum len threshold.",
        type=int,
        default=3,
    )
    parser.add_argument(
        "--system_prompt",
        help="system prompt message.",
        type=str,
        default=DEFAULT_SYSTEM_PROMPT,
    )
    parser.add_argument("--think", help="Think enable (default).", action="store_true")
    parser.add_argument(
        "--no-think", dest="think", help="Think disable.", action="store_false"
    )
    parser.set_defaults(think=True)

    parser.add_argument(
        "--discard-think",
        dest="discard_think",
        help="discard think text. Use --discard-think=False to keep it (default: True).",
        nargs="?",
        const=True,
        type=str_to_bool,
        default=True,
    )

    parser.add_argument(
        "--reset_chat_history",
        help="Reset chat history before each translation request (default).",
        action="store_true",
    )

    parser.add_argument(
        "--no_reset_chat_history",
        dest="reset_chat_history",
        help="Translate without resetting chat history between requests.",
        action="store_false",
    )
    parser.set_defaults(reset_chat_history=True)

    parser.add_argument(
        "--extra_prompt", help="Extra prompt to append", type=str, default=""
    )
    parser.add_argument(
        "--prompt",
        help="prompt text.",
        type=str,
        default=DEFAULT_PROMPT,
    )

    parser.add_argument(
        "--server_api_key",
        help="llama-server api key specified on the server start",
        default="a",
    )

    parser.add_argument("--server_url", type=str, default="http://127.0.0.1:8888/v1")

    args = parser.parse_args()
    input_files = resolve_input_files(args, parser)

    chat_engine = build_chat_engine(args)
    input_label = args.input_file or args.input_dir or ""

    output_dir = os.path.dirname(os.path.abspath(args.output_file))
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    with io.open(args.output_file, mode="w", encoding="utf-8") as w:
        # HTML header
        w.write("<html>\n")
        w.write("<head>\n")
        w.write('<meta charset="utf-8">\n')
        w.write(f"<title>{TGT_LANG} {input_label} {args.model_name}</title>\n")
        w.write("</head>\n")
        w.write("<body>\n\n")

        w.write(f"Translator model: {args.model_name}<br />\n")
        for in_file in input_files:
            translate_one_file(chat_engine, args, in_file, w)

        txt = f"Translation task took {(time.time() - start_time):.3f} sec."

        w.write(txt)
        print(txt, flush=True)

        # HTML footer
        w.write("</body>")
        w.write("</html>")


if __name__ == "__main__":
    main()
