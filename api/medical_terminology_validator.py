import re
from typing import List, Dict, Tuple

class MedicalTerminologyValidator:
    """医疗术语校验工具"""
    
    # 常见医学术语词典
    MEDICAL_TERMS = {
        # 肿瘤相关
        "腺癌": "adenocarcinoma",
        "鳞癌": "squamous cell carcinoma",
        "印戒细胞癌": "signet ring cell carcinoma",
        "黏液腺癌": "mucinous adenocarcinoma",
        
        # 分期相关
        "T0": "T0 stage",
        "T1": "T1 stage",
        "T2": "T2 stage",
        "T3": "T3 stage",
        "T4": "T4 stage",
        "T4a": "T4a stage",
        "T4b": "T4b stage",
        "N0": "N0 stage",
        "N1": "N1 stage",
        "N2": "N2 stage",
        "N3": "N3 stage",
        "N3a": "N3a stage",
        "N3b": "N3b stage",
        "N4": "N4 stage",
        "M0": "M0 stage",
        "M1": "M1 stage",
        
        # 分化程度
        "高分化": "well differentiated",
        "中分化": "moderately differentiated",
        "低分化": "poorly differentiated",
        "未分化": "undifferentiated",
        
        # Lauren分型
        "肠型": "intestinal type",
        "弥漫型": "diffuse type",
        "混合型": "mixed type",
        
        # 侵犯情况
        "脉管侵犯": "vascular invasion",
        "神经侵犯": "perineural invasion",
        "浆膜侵犯": "serosal invasion",
        
        # 淋巴结转移
        "淋巴结转移": "lymph node metastasis",
        "LN": "lymph node",
        
        # 远处转移
        "肝转移": "liver metastasis",
        "肺转移": "lung metastasis",
        "骨转移": "bone metastasis",
        "腹膜转移": "peritoneal metastasis"
    }
    
    # 常见错误术语
    COMMON_ERRORS = {
        "腺Ca": "腺癌",
        "鳞Ca": "鳞癌",
        "印戒细胞": "印戒细胞癌",
        "粘液腺癌": "黏液腺癌",
        "高中分化": "中高分化",
        "低中分化": "中低分化",
        "脉管侵润": "脉管侵犯",
        "神经侵润": "神经侵犯"
    }
    
    @classmethod
    def validate_terminology(cls, text: str) -> Dict:
        """
        校验文本中的医学术语
        
        Args:
            text: 待校验的文本
            
        Returns:
            包含校验结果的字典
        """
        if not text:
            return {
                "original_text": text,
                "validated_text": text,
                "errors": [],
                "suggestions": [],
                "valid_terms": [],
                "confidence": 1.0
            }
        
        validated_text = text
        errors = []
        suggestions = []
        valid_terms = []
        
        # 检查常见错误术语
        for error_term, correct_term in cls.COMMON_ERRORS.items():
            if error_term in text:
                errors.append(f"发现错误术语: '{error_term}'")
                suggestions.append(f"建议修改为: '{correct_term}'")
                validated_text = validated_text.replace(error_term, correct_term)
        
        # 识别有效医学术语
        for term in cls.MEDICAL_TERMS:
            if term in validated_text:
                valid_terms.append({
                    "term": term,
                    "english": cls.MEDICAL_TERMS[term]
                })
        
        # 计算置信度
        confidence = 1.0
        if errors:
            confidence = max(0.5, 1.0 - len(errors) * 0.1)
        
        return {
            "original_text": text,
            "validated_text": validated_text,
            "errors": errors,
            "suggestions": suggestions,
            "valid_terms": valid_terms,
            "confidence": confidence
        }
    
    @classmethod
    def extract_medical_terms(cls, text: str) -> List[Dict]:
        """
        从文本中提取医学术语
        
        Args:
            text: 待提取的文本
            
        Returns:
            提取的医学术语列表
        """
        terms = []
        for term in cls.MEDICAL_TERMS:
            if term in text:
                terms.append({
                    "term": term,
                    "english": cls.MEDICAL_TERMS[term],
                    "count": text.count(term)
                })
        return terms
    
    @classmethod
    def validate_staging_terms(cls, staging_text: str) -> Dict:
        """
        校验分期相关术语
        
        Args:
            staging_text: 分期文本
            
        Returns:
            校验结果
        """
        staging_patterns = [
            r'T[1-4][a-b]?',
            r'N[0-3][a-b]?', 
            r'M[0-1]'
        ]
        
        found_stages = []
        for pattern in staging_patterns:
            matches = re.findall(pattern, staging_text)
            found_stages.extend(matches)
        
        # 检查分期术语的有效性
        valid_stages = []
        invalid_stages = []
        
        for stage in found_stages:
            if stage in cls.MEDICAL_TERMS:
                valid_stages.append(stage)
            else:
                invalid_stages.append(stage)
        
        return {
            "found_stages": found_stages,
            "valid_stages": valid_stages,
            "invalid_stages": invalid_stages,
            "has_valid_staging": len(valid_stages) > 0
        }
