package openai

import (
	"encoding/json"
	"fmt"
	"mime/multipart"
	"sort"

	"github.com/maximhq/bifrost/core/providers/utils"
	"github.com/maximhq/bifrost/core/schemas"
	"github.com/tidwall/gjson"
)

// ToBifrostTranscriptionRequest converts an OpenAI transcription request to Bifrost format
func (request *OpenAITranscriptionRequest) ToBifrostTranscriptionRequest(ctx *schemas.BifrostContext) *schemas.BifrostTranscriptionRequest {
	provider, model := schemas.ParseModelString(request.Model, "")

	return &schemas.BifrostTranscriptionRequest{
		Provider: provider,
		Model:    model,
		Input: &schemas.TranscriptionInput{
			File:     request.File,
			Filename: request.Filename,
		},
		Params:    &request.TranscriptionParameters,
		Fallbacks: schemas.ParseFallbacks(request.Fallbacks),
	}
}

// ToOpenAITranscriptionRequest converts a Bifrost transcription request to OpenAI format
func ToOpenAITranscriptionRequest(bifrostReq *schemas.BifrostTranscriptionRequest) *OpenAITranscriptionRequest {
	if bifrostReq == nil || bifrostReq.Input.File == nil {
		return nil
	}

	transcriptionInput := bifrostReq.Input
	params := bifrostReq.Params

	openaiReq := &OpenAITranscriptionRequest{
		Model:    bifrostReq.Model,
		File:     transcriptionInput.File,
		Filename: transcriptionInput.Filename,
	}

	if params != nil {
		openaiReq.TranscriptionParameters = *params
		openaiReq.ExtraParams = params.ExtraParams
	}

	return openaiReq
}

// ParseTranscriptionFormDataBodyFromRequest parses the transcription request and writes it to the multipart form.
func ParseTranscriptionFormDataBodyFromRequest(writer *multipart.Writer, openaiReq *OpenAITranscriptionRequest, providerName schemas.ModelProvider) *schemas.BifrostError {
	// Add model field before the file so upstreams can route without buffering the audio payload.
	if err := writer.WriteField("model", openaiReq.Model); err != nil {
		return utils.NewBifrostOperationError("failed to write model field", err)
	}

	// Add optional fields
	if openaiReq.Language != nil {
		if err := writer.WriteField("language", *openaiReq.Language); err != nil {
			return utils.NewBifrostOperationError("failed to write language field", err)
		}
	}

	if openaiReq.Prompt != nil {
		if err := writer.WriteField("prompt", *openaiReq.Prompt); err != nil {
			return utils.NewBifrostOperationError("failed to write prompt field", err)
		}
	}

	if openaiReq.ResponseFormat != nil {
		if err := writer.WriteField("response_format", *openaiReq.ResponseFormat); err != nil {
			return utils.NewBifrostOperationError("failed to write response_format field", err)
		}
	}

	if openaiReq.Temperature != nil {
		if err := writer.WriteField("temperature", fmt.Sprintf("%g", *openaiReq.Temperature)); err != nil {
			return utils.NewBifrostOperationError("failed to write temperature field", err)
		}
	}

	for _, granularity := range openaiReq.TimestampGranularities {
		if err := writer.WriteField("timestamp_granularities[]", granularity); err != nil {
			return utils.NewBifrostOperationError("failed to write timestamp_granularities field", err)
		}
	}

	for _, include := range openaiReq.Include {
		if err := writer.WriteField("include[]", include); err != nil {
			return utils.NewBifrostOperationError("failed to write include field", err)
		}
	}

	if openaiReq.Stream != nil && *openaiReq.Stream {
		if err := writer.WriteField("stream", "true"); err != nil {
			return utils.NewBifrostOperationError("failed to write stream field", err)
		}
	}

	// Forward provider-specific passthrough params (e.g. chunking_strategy, required by
	// OpenAI diarization models).
	if bifrostErr := writeExtraFormFields(writer, openaiReq.ExtraParams); bifrostErr != nil {
		return bifrostErr
	}

	// Add file field last so large multipart uploads don't block model discovery upstream.
	filename := openaiReq.Filename
	if filename == "" {
		filename = utils.AudioFilenameFromBytes(openaiReq.File)
	}
	fileWriter, err := writer.CreateFormFile("file", filename)
	if err != nil {
		return utils.NewBifrostOperationError("failed to create form file", err)
	}
	if _, err := fileWriter.Write(openaiReq.File); err != nil {
		return utils.NewBifrostOperationError("failed to write file data", err)
	}

	// Close the multipart writer
	if err := writer.Close(); err != nil {
		return utils.NewBifrostOperationError("failed to close multipart writer", err)
	}

	return nil
}

func writeExtraFormFields(writer *multipart.Writer, extraParams map[string]interface{}) *schemas.BifrostError {
	if len(extraParams) == 0 {
		return nil
	}
	extraKeys := make([]string, 0, len(extraParams))
	for key := range extraParams {
		extraKeys = append(extraKeys, key)
	}
	sort.Strings(extraKeys)
	for _, key := range extraKeys {
		var fieldValue string
		switch v := extraParams[key].(type) {
		case string:
			fieldValue = v
		default:
			encoded, err := schemas.MarshalSorted(v)
			if err != nil {
				return utils.NewBifrostOperationError(fmt.Sprintf("failed to encode %s field", key), err)
			}
			fieldValue = string(encoded)
		}
		if err := writer.WriteField(key, fieldValue); err != nil {
			return utils.NewBifrostOperationError(fmt.Sprintf("failed to write %s field", key), err)
		}
	}
	return nil
}

var transcriptionSchemaFields = map[string]bool{
	"duration": true, "language": true, "logprobs": true, "segments": true,
	"task": true, "text": true, "usage": true, "words": true,
}

func TranscriptionProviderFields(body []byte) map[string]json.RawMessage {
	parsed := gjson.ParseBytes(body)
	if !parsed.IsObject() {
		return nil
	}
	var fields map[string]json.RawMessage
	parsed.ForEach(func(key, value gjson.Result) bool {
		if transcriptionSchemaFields[key.Str] {
			return true
		}
		if fields == nil {
			fields = make(map[string]json.RawMessage)
		}
		fields[key.Str] = json.RawMessage(value.Raw)
		return true
	})
	return fields
}
