from pydantic import BaseModel, Field
from typing import List, Dict

class EssayInput(BaseModel):
    user_text: str
    target_score: int
    chat_history: List[Dict[str, str]] = []

class FeedbackOutput(BaseModel):
    is_essay: bool = Field(description="Kullanıcının gönderdiği metin değerlendirilecek bir İngilizce yazı/soru mu? (Sohbet ise false yap)")
    task_type: str = Field(default="", description="is_essay true ise görev tipini yaz, sohbet ise boş bırak.")
    raw_score: int = Field(default=0, description="is_essay true ise 1-6 arası puan ver, sohbet ise 0 ver.")
    feedback_message: str = Field(description="İster makale geri bildirimi ister normal sohbet cevabı olsun, Markdown formatında samimi yanıtın.")