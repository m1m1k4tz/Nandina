/*
 * Copyright (C) 2026 Project Nandina
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef NANDINA_CMAKE_ANDROID_SHIMS_ANDROID_NATIVE_ACTIVITY_H_
#define NANDINA_CMAKE_ANDROID_SHIMS_ANDROID_NATIVE_ACTIVITY_H_

#include <jni.h>
#include <stddef.h>
#include <stdint.h>

#include "android/input.h"
#include "android/native_window_jni.h"
#include "android/rect.h"

struct AAssetManager;
typedef struct AAssetManager AAssetManager;

struct ANativeActivity;

typedef struct ANativeActivityCallbacks {
  void (*onStart)(struct ANativeActivity* activity);
  void (*onResume)(struct ANativeActivity* activity);
  void* (*onSaveInstanceState)(struct ANativeActivity* activity, size_t* outSize);
  void (*onPause)(struct ANativeActivity* activity);
  void (*onStop)(struct ANativeActivity* activity);
  void (*onDestroy)(struct ANativeActivity* activity);
  void (*onWindowFocusChanged)(struct ANativeActivity* activity, int hasFocus);
  void (*onNativeWindowCreated)(struct ANativeActivity* activity, ANativeWindow* window);
  void (*onNativeWindowResized)(struct ANativeActivity* activity, ANativeWindow* window);
  void (*onNativeWindowRedrawNeeded)(struct ANativeActivity* activity, ANativeWindow* window);
  void (*onNativeWindowDestroyed)(struct ANativeActivity* activity, ANativeWindow* window);
  void (*onInputQueueCreated)(struct ANativeActivity* activity, AInputQueue* queue);
  void (*onInputQueueDestroyed)(struct ANativeActivity* activity, AInputQueue* queue);
  void (*onContentRectChanged)(struct ANativeActivity* activity, const ARect* rect);
  void (*onConfigurationChanged)(struct ANativeActivity* activity);
  void (*onLowMemory)(struct ANativeActivity* activity);
} ANativeActivityCallbacks;

typedef struct ANativeActivity {
  struct ANativeActivityCallbacks* callbacks;
  JavaVM* vm;
  JNIEnv* env;
  jobject clazz;
  const char* internalDataPath;
  const char* externalDataPath;
  int32_t sdkVersion;
  void* instance;
  AAssetManager* assetManager;
  const char* obbPath;
} ANativeActivity;

typedef void ANativeActivity_createFunc(ANativeActivity* activity,
                                        void* savedState,
                                        size_t savedStateSize);

#endif  // NANDINA_CMAKE_ANDROID_SHIMS_ANDROID_NATIVE_ACTIVITY_H_
