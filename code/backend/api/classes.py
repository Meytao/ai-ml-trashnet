"""6 类垃圾信息接口。"""

from fastapi import APIRouter

from ..core.config import CLASS_INFO, CLASS_NAMES_EN

router = APIRouter(prefix="/api/classes", tags=["classes"])


@router.get("")
def get_classes() -> dict:
    return {
        "classes": [
            {
                "name_en": name,
                "name_cn": CLASS_INFO[name]["cn"],
                "color": CLASS_INFO[name]["color"],
                "tip": CLASS_INFO[name]["tip"],
            }
            for name in CLASS_NAMES_EN
        ]
    }
