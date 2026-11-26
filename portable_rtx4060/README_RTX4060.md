# LAT-FaceNAS — جلسة القياس على الكرت الثاني (RTX 4060)

هذه الحزمة تقيس زمن 99 معمارية على الكرت الثاني بخمسة مسارات تشغيل، بنفس بروتوكول الجلسة الكاملة على 3080 Ti.
لا تحتاج بيانات وجوه ولا أوزان مدرّبة: الأوزان عشوائية، والزمن لا يتأثر بها.

## 1. المتطلبات

- Windows، وتعريف NVIDIA حديث: يجب أن يُظهر الأمر التالي نسخة CUDA بقيمة 12.4 أو أعلى:

```
nvidia-smi
```

- Anaconda أو Miniconda.
- نحو 15 GB مساحة فارغة (torch وTensorRT وملفات ONNX والمحركات).
- انسخ المجلد إلى مسار قصير بلا مسافات ولا حروف عربية، مثلاً:

```
D:\LATFaceNAS_portable_rtx4060
```

## 2. إنشاء البيئة (مرة واحدة، من Anaconda Prompt)

نفس البيئة التي أنشأناها على اللابتوب الأول:

```
conda create -n latort python=3.11 -y
conda activate latort
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
pip install onnxruntime-gpu==1.20.2 numpy onnx
pip install tensorrt-cu12==10.4.0
```

ملاحظات من التجربة الأولى:

- النسخة 1.20.1 من onnxruntime-gpu غير موجودة على PyPI، والصحيحة هي 1.20.2.
- تحميل torch كبير (نحو 2.5 GB)، وإن انقطع يستأنف pip تلقائياً.
- بناء tensorrt-cu12 يأخذ عدة دقائق لأنه ينزّل مكتبات NVIDIA، فلا توقفه.
- إن فشل تثبيت TensorRT فأكمل بدونه، وأضف الخيار التالي لكل الأوامر في الخطوة 4:

```
-NoTrt
```

مسار Python في هذه البيئة يكون عادة:

```
C:\Users\<اسم المستخدم>\anaconda3\envs\latort\python.exe
```

## 3. تجهيز اللابتوب قبل القياس

- موصول بالكهرباء طوال الجلسة.
- وضع الطاقة: أفضل أداء.
- إلغاء السكون والإسبات وشاشة التوقف أثناء الجلسة.
- إغلاق المتصفح وأي برنامج يستخدم الكرت.
- عدم استخدام اللابتوب أثناء القياس.

## 4. التشغيل (من PowerShell أو Anaconda Prompt)

استبدل المسار بمسار Python في بيئتك.

```
powershell -ExecutionPolicy Bypass -File D:\LATFaceNAS_portable_rtx4060\run_rtx4060.ps1 -Check -Python C:\Users\<user>\anaconda3\envs\latort\python.exe
```

يجب أن يظهر:

```
torch 2.5.1+cu124 CUDA 12.4 available True
GPU NVIDIA GeForce RTX 4060 Laptop GPU
onnxruntime 1.20.2 [... 'TensorrtExecutionProvider', 'CUDAExecutionProvider' ...]
```

ثم الاختبار السريع (3 إلى 5 دقائق). أرسل ناتجه قبل الجلسة الكاملة:

```
powershell -ExecutionPolicy Bypass -File D:\LATFaceNAS_portable_rtx4060\run_rtx4060.ps1 -Smoke -Python C:\Users\<user>\anaconda3\envs\latort\python.exe
```

ثم الجلسة الكاملة (10 إلى 12 ساعة تقريباً، والأنسب ليلاً):

```
powershell -ExecutionPolicy Bypass -File D:\LATFaceNAS_portable_rtx4060\run_rtx4060.ps1 -Full -Python C:\Users\<user>\anaconda3\envs\latort\python.exe
```

إن انقطعت الجلسة، أعد الأمر نفسه وستكمل من حيث توقفت.

ثم التحليل:

```
powershell -ExecutionPolicy Bypass -File D:\LATFaceNAS_portable_rtx4060\run_rtx4060.ps1 -Analyze -Python C:\Users\<user>\anaconda3\envs\latort\python.exe
```

## 5. ما ترسله بعد الانتهاء

المجلد كاملاً، عدا المجلدين onnx وtrt_cache (كبيران ولا حاجة لهما):

```
D:\LATFaceNAS_portable_rtx4060\results\stage2\compiled_pc_cuda_rtx4060
```

انسخه إلى اللابتوب الأول داخل:

```
D:\LATFaceNAS_Final\results\stage2\
```

## ملاحظات

- لا تعدّل أي ملف داخل الحزمة: طريقة قراءة النتيجة مسجلة مسبقاً في stage2\PROTOCOL.md (القسم 12).
- أول جولة (التمهيدية) أبطأ لأن TensorRT يبني محركاً لكل معمارية، وهي مستبعدة من التحليل.
- إن ظهرت رسائل تبدأ بالعلامة التالية فأرسلها فوراً ولا تنتظر نهاية الجلسة:

```
[!]
```
