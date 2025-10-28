# src/features/sentiment_dataset.py

import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer
import os


class TurkishSentimentDataset(Dataset):
    """
        Türkçe Ürün Yorumları Duygu Analiz Veri Seti için PyTorch Özel Dataset Sınıfı.
        3 duygu sınıfını (Olumlu, Olumsuz, Tarafsız) işler ve BERT tokenizasyonunu uygular.
    """

    def __init__(self, data_path, model_name="dbmdz/bert-base-turkish-cased", max_len=128):
        '''
        Args:
            data_path (str): CSV veri setinin tam yolu.
            model_name (str): Kullanılacak BERT modelinin adı.
            max_len (int): BERT modelinin maksimum dizi uzunluğu.
        '''

        # 1 VERİ YÜKLEME (CSV   UTF-16 kodlamasıyla yüklenecek
        try:
            self.data = pd.read_csv(data_path, encoding="utf-16")
        except UnicodeDecodeError:
            # utf-16 hatası alınırsa, farklı bir kodlamayla utf-8 tekrar dene
            self.data = pd.read_csv(data_path, encoding="utf-8")

        # sütun isimlerini standartlaştırma
        self.data.columns = ["Gorus", "Duygu"]

        # hugginface tokenizerı yükleme
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.max_len = max_len

        # duygu etiketlerini sayısallaştırma
        # 0:Olumsuz   1:Tarafsız    2:Olumlu
        self.labels_map = {"Olumsuz":0, "Tarafsız":1, "Olumlu":2}
        self.data["label_id"] = self.data["Duygu"].map(self.labels_map)

        # eksik veri temizleme ve etiketi olmayanları çıkarma
        self.data = self.data.dropna(subset=["Gorus", "label_id"])
        self.data = self.data[self.data["label_id"].isin(self.labels_map.values())]

    def __len__(self):
        "verisetindeki toplam örnek sayısı"
        return len(self.data)


    def __getitem__(self, idx):
        "belirtilen indexteki tek bir örneği işler ve tensor olarak döndürür"
        row = self.data.iloc[idx]
        text = str(row["Gorus"])
        label = row["label_id"]

        # tokenization
        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens = True,
            max_length = self.max_len,
            padding = "max_length",
            truncation = True,
            return_attention_mask = True,
            return_tensors = "pt"
        )

        return {
            "input_ids": encoding["input_ids"].flatten(),
            "attention_mask": encoding["attention_mask"].flatten(),
            "labels": torch.tensor(label, dtype=torch.long)
        }


# dosyayı doğrudan çalıştırmak için test bölümü
if __name__ == "__main__":
    # dosya yolunu proje kök dizinine ayarlama
    CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_FILE = os.path.join(CURRENT_DIR, "..", "..", "data", "raw", "duygu_analizi_urun_yorumlari.csv")

    print(f"Test için Veriseti yolu : {DATA_FILE}")

    try:
        # maximum dizi uzunluğu (max_len) daha uzun metinler için 256 olarak belirlendi
        sentiment_dataset = TurkishSentimentDataset(data_path=DATA_FILE, max_len=256)
        print(f"\n[BAŞARILI] Toplam kullanılabilir örnek sayısı : {len(sentiment_dataset)}")
        print(f"Sınıf Etiketleri : {sentiment_dataset.labels_map}")

        # ilk örneği kontrol etme
        sample = sentiment_dataset[5]
        print("\n--- 5. Örnek (Tensor Formatında")
        print(f"Input IDs Şekli : {sample['input_ids'].shape}")
        print(f"Ekiket : {sample['labels'].item()}   (Duygu: {sentiment_dataset.data.iloc[5]['Duygu']})")
    except FileNotFoundError:
        print(f"\n[HATA] Veri Dosyası Bulunamadı {DATA_FILE}")
    except Exception as e:
        print(f"\n[HATA] Kod çalışırken beklenmedik bir hata oluştu : {e}")


