# MNIST NN using pytorch (GPU)

Bu yazıda daha önce geliştirdiğimiz bir *neural network*’u GPU üzerinde çalıştıracağız. CPU versiyonundan farklı olarak, bu GPU versiyonu **dinamik device** seçimi, **bellek yönetimi** ve **performans profiling** araçlarını kullanarak eğitim hızını maksimize edecek.

Eğer okumadıysanız, önce yazının CPU versiyonunu okumanızı tavsiye ederim: [https://github.com/elifsyigit/MNIST-Digit-Classification-with-PyTorch--CPU-/blob/main/explanation.md](https://github.com/elifsyigit/MNIST-Digit-Classification-with-PyTorch--CPU-/blob/main/explanation.md)

```python
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,pin_memory=True,num_workers=4,persistent_workers=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,pin_memory=True,num_workers=4,persistent_workers=True)
```

Burada CPU versiyonundan farklı olarak üç yeni parametre ekliyoruz:

**`pin_memory=True`:** Veriyi RAM'de "sabitlenmiş" (pinned) bir bölgede tutuyor. Normal RAM'den GPU'ya veri transferi yavaştır çünkü işletim sistemi önce veriyi başka bir yere kopyalar. Pinned memory bu ara adımı atlayarak CPU-GPU transferini hızlandırıyor.

**`num_workers=4`:** Veri yüklemeyi 4 ayrı CPU işlemcisinde paralel yapıyor. Ana thread eğitim yaparken, worker'lar arka planda bir sonraki batch'i hazırlıyor. Böylece GPU "veri bekliyorum" diye boşta kalmıyor.

**`persistent_workers=True`:** Normalde her epoch'ta worker'lar yeniden başlatılır (yavaşlatır). Bu parametre worker'ları canlı tutuyor, epoch'lar arası geçişi hızlandırıyor.

```python
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
```

`if __name__ == "__main__"` kullanmamızın asıl nedeni `num_workers` parametresi. DataLoader worker'ları oluştururken Python'un multiprocessing modülünü kullanıyor. Windows'ta multiprocessing, her worker için script'i baştan çalıştırıyor. Eğer `if __name__ == "__main__"` kullanmazsak:

1. Ana script çalışır, DataLoader 4 worker oluşturur
2. Her worker script'i baştan çalıştırır
3. Her worker kendi DataLoader'ını oluşturmaya çalışır
4. Her worker'ın DataLoader'ı kendi worker'larını oluşturmaya çalışır
5. Sonsuz döngü → program çöker

`if __name__ == "__main__"` ile eğitim kodunu sarmalayınca, worker'lar script'i import ettiğinde bu blok çalışmıyor, sadece ana process'te çalışıyor.

`torch.cuda.is_available()` sisteminizde CUDA destekli GPU olup olmadığını kontrol ediyor. Varsa `device` GPU'yu (`cuda`), yoksa CPU'yu işaret ediyor.

`.to(device)` modelin tüm parametrelerini belirtilen device'a taşıyor. Bu satırdan sonra modelin ağırlıkları GPU belleğinde (VRAM) tutuluyor.

```python
def run_profiler(model, loader):
        model.train()
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA
            ],
            record_shapes=True,
            profile_memory=True
        ) as prof:
            for step, (data, target) in enumerate(loader):
                if step >= 10:
                    break
                data = data.to(device, non_blocking=True)
                target = target.to(device, non_blocking=True)

                optimizer.zero_grad()
                output = model(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()
        print("\n=== PROFILER RESULTS ===")
        print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))
```

Profiler, kodunuzun performans sorunlarını teşhis etmenin en güçlü aracı. "Neden eğitim yavaş?" sorusuna cevap veriyor.

### Profiler'ı Kurmak

```python
with torch.profiler.profile(
    activities=[
        torch.profiler.ProfilerActivity.CPU,
        torch.profiler.ProfilerActivity.CUDA
    ],
    record_shapes=True,
    profile_memory=True
) as prof:
```

`activities` parametresi neyi izleyeceğimizi belirtiyor. Hem CPU hem CUDA (GPU) işlemlerini izliyoruz. Böylece veri transferinin mi, hesaplamanın mı yavaş olduğunu görebiliyoruz.

`record_shapes=True` her işlemde tensor'ların boyutlarını kaydediyor. Mesela "forward pass'te 32x784 boyutunda bir tensor işleniyor" gibi. Bu, beklenmeyen büyük tensorları yakalamamız için.

`profile_memory=True` bellek kullanımını da izliyor. Hangi işlemler ne kadar bellek harcıyor, bunu görüyoruz.

### Sadece İlk 10 Batch'i Profile Etmek

```python
for step, (data, target) in enumerate(loader):
    if step >= 10:
        break
```

Profiler her işlemi kaydediyor, bu yüzden ciddi bir overhead (yavaşlama) yaratıyor. Tüm eğitimi profile etmek gereksiz ve çok yavaş olur. İlk 10 batch performans hakkında yeterli bilgi veriyor çünkü işlemler tekrarlı .( 100. batch de aynı şeyleri yapıyor)

### Profiler İçinde Normal Eğitim Döngüsü

```python
data = data.to(device, non_blocking=True)
target = target.to(device, non_blocking=True)

optimizer.zero_grad()
output = model(data)
loss = criterion(output, target)
loss.backward()
optimizer.step()
```

Profiler içinde normal eğitim kodunuzu çalıştırıyorsunuz. Profiler arka planda her şeyi kaydediyor: veri transferi ne kadar sürdü, forward pass ne kadar sürdü, backward pass ne kadar sürdü, her CUDA kernel'i ne kadar sürdü vs.

### Sonuçları Görüntülemek

```python
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))
```

`key_averages()`aynı tip işlemleri grupluyor ve ortalamalarını alıyor. Mesela 10 batch'te 10 kere backward pass yaptınız, profiler bunların ortalamasını gösteriyor.

`sort_by=“cuda_time_total”` en çok GPU zamanı harcayan işlemleri en üste koyuyor. Böylece darboğazı hemen görüyorsunuz.

`row_limit=10` sadece ilk 10 satırı gösteriyor (en yavaş 10 işlem).