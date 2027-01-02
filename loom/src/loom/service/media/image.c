// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/service/media/image.h"

#include <string.h>

#include "iree/base/internal/base64.h"
#include "iree/base/internal/json.h"
#include "loom/service/media/image_codecs.h"

// Ordinary data URLs and bare video frames decode directly from the request.
// Only JSON escapes need a temporary transport buffer.
static iree_status_t loom_service_media_image_source_decode(
    loom_service_media_image_source_t source, iree_host_size_t maximum_length,
    iree_allocator_t host_allocator, iree_codec_image_format_t* out_format,
    iree_byte_span_t* out_data) {
  const bool has_escapes =
      source.value.size > 0 &&
      memchr(source.value.data, '\\', source.value.size) != NULL;
  iree_host_size_t transport_length = source.value.size;
  if (has_escapes) {
    IREE_RETURN_IF_ERROR(
        iree_json_unescape_string(source.value, 0, NULL, &transport_length));
  }
  const iree_host_size_t maximum_encoded_length =
      iree_base64_encoded_size(maximum_length);
  iree_host_size_t maximum_transport_length = 0;
  if (maximum_encoded_length == IREE_HOST_SIZE_MAX ||
      !iree_host_size_checked_add(
          maximum_encoded_length,
          source.format
              ? 0
              : sizeof("data:image/x-portable-arbitrarymap;base64,") - 1,
          &maximum_transport_length) ||
      transport_length > maximum_transport_length) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "encoded image exceeds the compressed byte bound");
  }
  if (!transport_length) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "encoded image is empty");
  }

  char* scratch = NULL;
  iree_string_view_t encoded = source.value;
  iree_status_t status = iree_ok_status();
  if (has_escapes) {
    IREE_RETURN_IF_ERROR(iree_allocator_malloc_uninitialized(
        host_allocator, transport_length, (void**)&scratch));
    status = iree_json_unescape_string(source.value, transport_length, scratch,
                                       &transport_length);
    encoded = iree_make_string_view(scratch, transport_length);
  }
  iree_codec_image_format_t format = source.format;
  if (iree_status_is_ok(status) && !format) {
    if (iree_string_view_consume_prefix(&encoded,
                                        IREE_SV("data:image/png;base64,"))) {
      format = IREE_CODEC_IMAGE_FORMAT_PNG;
    } else if (iree_string_view_consume_prefix(
                   &encoded, IREE_SV("data:image/jpeg;base64,")) ||
               iree_string_view_consume_prefix(
                   &encoded, IREE_SV("data:image/jpg;base64,"))) {
      format = IREE_CODEC_IMAGE_FORMAT_JPEG;
    } else if (iree_string_view_consume_prefix(
                   &encoded, IREE_SV("data:image/gif;base64,"))) {
      format = IREE_CODEC_IMAGE_FORMAT_GIF;
    } else if (iree_string_view_consume_prefix(
                   &encoded, IREE_SV("data:image/webp;base64,"))) {
      format = IREE_CODEC_IMAGE_FORMAT_WEBP;
    } else if (iree_string_view_consume_prefix(
                   &encoded,
                   IREE_SV("data:image/x-portable-arbitrarymap;base64,"))) {
      format = IREE_CODEC_IMAGE_FORMAT_PAM;
    } else {
      status = iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "image_url must be a base64 PNG, JPEG, GIF, WebP, or PAM data URL");
    }
  }
  iree_host_size_t decoded_length = 0;
  if (iree_status_is_ok(status)) {
    decoded_length = iree_base64_decoded_size(encoded);
    if (!decoded_length || decoded_length == IREE_HOST_SIZE_MAX ||
        decoded_length > maximum_length) {
      status = iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "compressed image must contain between 1 and %" PRIhsz " bytes",
          maximum_length);
    }
  }
  uint8_t* data = NULL;
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc_uninitialized(host_allocator, decoded_length,
                                                 (void**)&data);
  }
  if (iree_status_is_ok(status)) {
    status = iree_base64_decode(
        encoded, iree_make_byte_span(data, decoded_length), &decoded_length);
  }
  iree_allocator_free(host_allocator, scratch);
  if (iree_status_is_ok(status)) {
    *out_format = format;
    *out_data = iree_make_byte_span(data, decoded_length);
  } else {
    iree_allocator_free(host_allocator, data);
  }
  return status;
}


// Parse RIFF/WAVE PCM16 header and locate the data subchunk bounds.
// Accepts 16 kHz mono or stereo signed 16-bit PCM (1..480000 frames).
static iree_status_t loom_service_media_wav_parse(
    iree_const_byte_span_t wav, uint32_t* out_channels,
    uint32_t* out_frames, iree_host_size_t* out_data_offset,
    iree_host_size_t* out_data_length) {
  if (wav.data_length < 44 ||
      memcmp(wav.data, "RIFF", 4) != 0 ||
      memcmp(wav.data + 8, "WAVE", 4) != 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "input_audio must be a valid RIFF/WAVE file");
  }
  const uint32_t riff_size = iree_unaligned_load_le_u32(wav.data + 4);
  if (riff_size < 12 || (iree_host_size_t)riff_size > wav.data_length - 8) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "WAV RIFF size exceeds payload size");
  }
  const iree_host_size_t riff_end = 8 + (iree_host_size_t)riff_size;
  bool have_fmt = false;
  bool have_data = false;
  uint16_t audio_format = 0;
  uint16_t channels = 0;
  uint32_t sample_rate = 0;
  uint32_t byte_rate = 0;
  uint16_t block_align = 0;
  uint16_t bits_per_sample = 0;
  iree_host_size_t data_offset = 0;
  iree_host_size_t data_length = 0;
  iree_host_size_t pos = 12;
  while (pos + 8 <= riff_end) {
    const uint8_t* hdr = wav.data + pos;
    const uint32_t chunk_len = iree_unaligned_load_le_u32(hdr + 4);
    const iree_host_size_t body = pos + 8;
    if (chunk_len > riff_end - body) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "WAV chunk length exceeds payload size");
    }
    if (memcmp(hdr, "fmt ", 4) == 0) {
      if (have_fmt) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "WAV contains duplicate fmt chunk");
      }
      if (chunk_len < 16) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "WAV fmt chunk is truncated");
      }
      audio_format = iree_unaligned_load_le_u16(wav.data + body);
      channels = iree_unaligned_load_le_u16(wav.data + body + 2);
      sample_rate = iree_unaligned_load_le_u32(wav.data + body + 4);
      byte_rate = iree_unaligned_load_le_u32(wav.data + body + 8);
      block_align = iree_unaligned_load_le_u16(wav.data + body + 12);
      bits_per_sample = iree_unaligned_load_le_u16(wav.data + body + 14);
      have_fmt = true;
    } else if (memcmp(hdr, "data", 4) == 0) {
      if (have_data) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "WAV contains duplicate data chunk");
      }
      data_offset = body;
      data_length = chunk_len;
      have_data = true;
    }
    iree_host_size_t step = (iree_host_size_t)chunk_len + (chunk_len & 1u);
    if (step > riff_end - body) {
      break;
    }
    pos = body + step;
  }
  if (!have_fmt || !have_data) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "WAV payload is missing fmt or data chunk");
  }
  if (audio_format != 1 || bits_per_sample != 16 ||
      (channels != 1 && channels != 2) ||
      sample_rate != LOOM_SERVICE_MEDIA_AUDIO_SAMPLE_RATE_16K) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "input_audio WAV must be 16 kHz mono or stereo 16-bit PCM");
  }
  const iree_host_size_t frame_bytes = (iree_host_size_t)channels * 2u;
  if (block_align != frame_bytes ||
      byte_rate != sample_rate * (uint32_t)frame_bytes) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "WAV fmt block_align or byte_rate is inconsistent");
  }
  if ((data_length % frame_bytes) != 0) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "input_audio WAV data chunk length %" PRIhsz
        " is not a multiple of frame size %" PRIhsz,
        data_length, frame_bytes);
  }
  const iree_host_size_t frames = data_length / frame_bytes;
  if (!frames || frames > LOOM_SERVICE_MEDIA_AUDIO_MAX_SAMPLES) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "input_audio WAV must contain between 1 and %" PRIu32 " samples",
        (uint32_t)LOOM_SERVICE_MEDIA_AUDIO_MAX_SAMPLES);
  }
  *out_channels = channels;
  *out_frames = (uint32_t)frames;
  *out_data_offset = data_offset;
  *out_data_length = frames * frame_bytes;
  return iree_ok_status();
}

static iree_status_t loom_service_media_audio_decode_wav(
    iree_const_byte_span_t wav, iree_byte_span_t dest) {
  uint32_t channels = 0, frames = 0;
  iree_host_size_t data_offset = 0, data_length = 0;
  IREE_RETURN_IF_ERROR(loom_service_media_wav_parse(
      wav, &channels, &frames, &data_offset, &data_length));
  const iree_host_size_t required = (iree_host_size_t)frames * sizeof(float);
  if (dest.data_length != required) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "audio destination has %zu bytes but WAV requires %zu",
        dest.data_length, required);
  }
  const uint8_t* src = wav.data + data_offset;
  float* out = (float*)dest.data;
  const float scale = 1.0f / (32768.0f * (float)channels);
  for (uint32_t i = 0; i < frames; ++i) {
    int32_t acc = 0;
    for (uint32_t ch = 0; ch < channels; ++ch) {
      int16_t s = (int16_t)iree_unaligned_load_le_u16(
          src + ((iree_host_size_t)i * channels + ch) * 2u);
      acc += s;
    }
    out[i] = (float)acc * scale;
  }
  return iree_ok_status();
}

static iree_status_t loom_service_media_image_inspect_compressed(
    iree_codec_image_format_t format, iree_const_byte_span_t compressed,
    const loom_service_media_image_limits_t* limits,
    loom_service_media_image_info_t* out_info) {
  memset(out_info, 0, sizeof(*out_info));
  if (format == LOOM_SERVICE_MEDIA_AUDIO_FORMAT_WAV) {
    uint32_t channels = 0, frames = 0;
    iree_host_size_t data_offset = 0, data_length = 0;
    IREE_RETURN_IF_ERROR(loom_service_media_wav_parse(
        compressed, &channels, &frames, &data_offset, &data_length));
    out_info->image.format = LOOM_SERVICE_MEDIA_AUDIO_FORMAT_WAV;
    out_info->image.width = frames;
    out_info->image.height = 1u;
    out_info->image.orientation = 1u;
    out_info->image.pixel_format = (iree_codec_image_pixel_format_t)sizeof(float);
    out_info->display_width = frames;
    out_info->display_height = 1u;
    out_info->compressed_length = compressed.data_length;
    out_info->pixel_length = (iree_host_size_t)frames * sizeof(float);
    loom_service_media_digest_compute(compressed, &out_info->digest);
    return iree_ok_status();
  }
  const iree_codec_image_codec_t* codec =
      loom_service_media_image_codec(format);
  if (!codec) {
    return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                            "image codec is disabled in this build");
  }
  iree_codec_image_inspection_t inspection = {
      .data = compressed,
  };
  codec->inspect(1, &inspection);
  iree_status_t status = inspection.status;
  out_info->image = inspection.info;
  uint64_t pixel_count = 0;
  if (iree_status_is_ok(status)) {
    pixel_count =
        (uint64_t)out_info->image.width * (uint64_t)out_info->image.height;
    if (!out_info->image.width || !out_info->image.height ||
        out_info->image.width > limits->width ||
        out_info->image.height > limits->height ||
        pixel_count > limits->pixels) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "image geometry %" PRIu32 "x%" PRIu32
                                " exceeds the configured bound",
                                out_info->image.width, out_info->image.height);
    }
  }
  if (iree_status_is_ok(status)) {
    if (pixel_count > IREE_HOST_SIZE_MAX / out_info->image.pixel_format) {
      status = iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                                "image pixel storage size overflow");
    }
  }
  if (iree_status_is_ok(status)) {
    const bool swaps_axes = out_info->image.orientation >= 5;
    out_info->display_width =
        swaps_axes ? out_info->image.height : out_info->image.width;
    out_info->display_height =
        swaps_axes ? out_info->image.width : out_info->image.height;
    out_info->compressed_length = compressed.data_length;
    out_info->pixel_length =
        (iree_host_size_t)pixel_count * out_info->image.pixel_format;
    loom_service_media_digest_compute(compressed, &out_info->digest);
  } else {
    memset(out_info, 0, sizeof(*out_info));
  }
  return status;
}

iree_status_t loom_service_media_image_input_initialize(
    loom_service_media_image_source_t source,
    const loom_service_media_image_limits_t* limits,
    iree_allocator_t host_allocator,
    loom_service_media_image_input_t* out_input) {
  memset(out_input, 0, sizeof(*out_input));
  iree_codec_image_format_t format;
  iree_byte_span_t compressed;
  IREE_RETURN_IF_ERROR(loom_service_media_image_source_decode(
      source, limits->compressed_bytes, host_allocator, &format, &compressed));
  iree_status_t status = loom_service_media_image_inspect_compressed(
      format,
      iree_make_const_byte_span(compressed.data, compressed.data_length),
      limits, &out_input->info);
  if (iree_status_is_ok(status)) {
    out_input->host_allocator = host_allocator;
    out_input->compressed_data = compressed.data;
  } else {
    iree_allocator_free(host_allocator, compressed.data);
  }
  return status;
}

void loom_service_media_image_input_release_data(
    loom_service_media_image_input_t* input) {
  iree_allocator_free(input->host_allocator, input->compressed_data);
  input->compressed_data = NULL;
}

iree_status_t loom_service_media_image_inspect(
    loom_service_media_image_source_t source,
    const loom_service_media_image_limits_t* limits,
    iree_allocator_t host_allocator,
    loom_service_media_image_info_t* out_info) {
  loom_service_media_image_input_t input;
  iree_status_t status = loom_service_media_image_input_initialize(
      source, limits, host_allocator, &input);
  *out_info = input.info;
  loom_service_media_image_input_release_data(&input);
  return status;
}

iree_status_t loom_service_media_image_decode_batch(
    iree_host_size_t count,
    const loom_service_media_image_input_t* const* inputs,
    const iree_byte_span_t* pixels, iree_allocator_t host_allocator,
    iree_status_t* out_statuses) {
  for (iree_host_size_t i = 0; i < count; ++i) {
    out_statuses[i] = iree_ok_status();
  }
  if (!count) {
    return iree_ok_status();
  }
  iree_host_size_t scratch_bytes = 0;
  if (!iree_host_size_checked_mul(count, sizeof(iree_codec_image_decoding_t),
                                  &scratch_bytes)) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "image batch scratch size overflow");
  }
  iree_codec_image_decoding_t* decoding = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, scratch_bytes, (void**)&decoding));
  for (iree_host_size_t i = 0; i < count; ++i) {
    if (pixels[i].data_length != inputs[i]->info.pixel_length) {
      out_statuses[i] = iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "pixel destination has %zu bytes but image requires %zu",
          pixels[i].data_length, inputs[i]->info.pixel_length);
    }
  }
  for (iree_host_size_t i = 0; i < count; ++i) {
    if (inputs[i]->info.image.format == LOOM_SERVICE_MEDIA_AUDIO_FORMAT_WAV &&
        iree_status_is_ok(out_statuses[i])) {
      out_statuses[i] = loom_service_media_audio_decode_wav(
          iree_make_const_byte_span(inputs[i]->compressed_data,
                                    inputs[i]->info.compressed_length),
          pixels[i]);
    }
  }
  const iree_codec_image_codec_t* const* codecs = NULL;
  const iree_host_size_t codec_count = loom_service_media_image_codecs(&codecs);
  for (iree_host_size_t c = 0; c < codec_count; ++c) {
    iree_host_size_t selected_count = 0;
    for (iree_host_size_t i = 0; i < count; ++i) {
      if (inputs[i]->info.image.format == codecs[c]->format &&
          iree_status_is_ok(out_statuses[i])) {
        decoding[selected_count++] = (iree_codec_image_decoding_t){
            .data = iree_make_const_byte_span(
                inputs[i]->compressed_data, inputs[i]->info.compressed_length),
            .info = &inputs[i]->info.image,
            .pixels = pixels[i]};
      }
    }
    if (!selected_count) {
      continue;
    }
    codecs[c]->decode(selected_count, decoding);
    iree_host_size_t selected_index = 0;
    for (iree_host_size_t i = 0; i < count; ++i) {
      if (inputs[i]->info.image.format == codecs[c]->format &&
          iree_status_is_ok(out_statuses[i])) {
        out_statuses[i] = decoding[selected_index++].status;
      }
    }
  }
  iree_allocator_free(host_allocator, decoding);
  return iree_ok_status();
}
