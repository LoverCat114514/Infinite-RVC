# 纯原生实现，仅保留基础 keep 规则

# Kotlin metadata
-keepattributes *Annotation*,InnerClasses,Signature,SourceFile,LineNumberTable

# 保留 App 内被反射使用的类
-keep class com.rvc.android.** { *; }

# 去无用警告
-dontwarn javax.annotation.**
-dontwarn org.codehaus.mojo.animal_sniffer.IgnoreJRERequirement
