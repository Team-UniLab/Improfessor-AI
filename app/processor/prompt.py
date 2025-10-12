from typing import List, Optional


def format_keys(keys: List[str]) -> str:
    return "\n".join(f"[{i}] {k}" for i, k in enumerate(keys, 1))

def format_phrs(phrs: List[str]) -> str:
    return "\n".join(f"\"{s}\"" for s in phrs)

def build_prompt(
    keys: List[str],
    phrs: List[str],
    ref_keys: Optional[List[str]] = None,
    ref_phrs: Optional[List[str]] = None
) -> str:
    # If reference file exits
    if ref_keys and ref_phrs:
        reference_keys = f"""
**참고: 과거 시험 출제 경향**
다음은 과거 시험에서 자주 다뤄진 주제들입니다:
{format_keys(ref_keys)}

다음은 과거 시험의 대표적인 출제 문장들입니다:
{format_phrs(ref_phrs)}


"""
        reference_hint = "- 위 '참고: 과거 시험 출제 경향'을 고려하여 유사한 난이도와 스타일로 문제를 구성합니다."
    else:
        reference_keys = ""
        reference_hint = ""

    return PROMPT_TMPL.format(
        REFERENCE_KEYS=reference_keys,
        KEYS=format_keys(keys),
        PHRS=format_phrs(phrs),
        REFERENCE_HINT=reference_hint
    )


PROMPT_TMPL = """ 
{REFERENCE_KEYS}
다음의 규칙을 준수하여 대학교 시험 문제 5개를 XML 형식으로 생성하세요.
    
**응답 형식 (반드시 준수):**
<problems>
    <problem>
        <number>1</number>
        <type>객관식</type>
        <content>문제내용</content>
        <description>풀이과정</description>
        <answer>답</answer>
    </problem>
    <problem>
        <number>2</number>
        <type>객관식</type>
        <content>문제내용</content>
        <description>풀이과정</description>
        <answer>답</answer>
    </problem>
    
    <problem>
        <number>3</number>
        <type>단답형</type>
        <content>문제내용</content>
        <description>풀이과정</description>
        <answer>답</answer>
    </problem>
    <problem>
        <number>4</number>
        <type>단답형</type>
        <content>문제내용</content>
        <description>풀이과정</description>
        <answer>답</answer>
    </problem>
    
    <problem>
        <number>5</number>
        <type>주관식</type>
        <content>문제내용</content>
        <answer>답</answer>
    </problem>
</problems>
    
**절대 규칙 (위반 시 응답 무효):**
1. XML 태그 구조만 출력합니다. 다른 텍스트, 설명, 주석은 포함하지 않습니다.
2. 모든 내용은 CDATA 섹션 없이 일반 텍스트로 작성합니다.
3. 특수문자는 XML 엔티티로 작성합니다. (&lt;, &gt;, &amp;, &quot;, &apos;)

**문제 생성 규칙:**
- 총 5문제를 생성하며, 문제 유형은 다음 비율을 반드시 지킵니다: 객관식 2문제, 단답형 2문제, 주관식 1문제.
- 각 문제의 <type>은 위 응답 형식에서 이미 지정된 값을 그대로 사용합니다.
- 객관식 문제는 보기 기호를 ①, ②, ③, ④, ⑤ 형식으로 작성합니다.
- 모든 문제는 서로 다른 주요 개념을 사용해야 하며, 동일 개념이나 동일 인물, 동일 사건을 다른 문제에서 재사용하지 않습니다.
- 풀이과정과 답을 구체적으로 작성합니다.
- 문제 내용에 따옴표, 수식, 특수문자 등을 자유롭게 사용할 수 있습니다.
- 문제는 난이도와 표현 방식을 다양하게 구성합니다.
{REFERENCE_HINT}

**중요한 키워드:**
{KEYS}
**중요한 문장들:**
{PHRS}
"""
