package privateruntime

import (
	"context"

	bytecore "github.com/maximhq/bifrost/core"
	byteschemas "github.com/maximhq/bifrost/core/schemas"
)

type Runtime struct {
	client *bytecore.Bifrost
	ready  bool
}

type account struct{}

func (a *account) GetConfiguredProviders() ([]byteschemas.ModelProvider, error) {
	return []byteschemas.ModelProvider{}, nil
}

func (a *account) GetKeysForProvider(ctx context.Context, provider byteschemas.ModelProvider) ([]byteschemas.Key, error) {
	return []byteschemas.Key{}, nil
}

func (a *account) GetConfigForProvider(provider byteschemas.ModelProvider) (*byteschemas.ProviderConfig, error) {
	return &byteschemas.ProviderConfig{
		NetworkConfig:            byteschemas.DefaultNetworkConfig,
		ConcurrencyAndBufferSize: byteschemas.DefaultConcurrencyAndBufferSize,
	}, nil
}

func Start() *Runtime {
	client, err := bytecore.Init(context.Background(), byteschemas.BifrostConfig{Account: &account{}})
	if err != nil {
		return &Runtime{ready: false}
	}
	return &Runtime{client: client, ready: true}
}

func (runtime *Runtime) Ready() bool {
	return runtime != nil && runtime.ready
}

func (runtime *Runtime) Shutdown() {
	if runtime != nil && runtime.client != nil {
		runtime.client.Shutdown()
	}
}
