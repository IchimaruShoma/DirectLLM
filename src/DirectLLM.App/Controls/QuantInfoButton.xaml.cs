using DirectLLM.App.ViewModels;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;

namespace DirectLLM.App.Controls;

/// <summary>The info button beside a quantization tag: its <see cref="QuantInfoCard"/> on hover, and on click, touch or
/// Enter in a flyout.</summary>
public sealed partial class QuantInfoButton : UserControl
{
    public static readonly DependencyProperty InfoProperty =
        DependencyProperty.Register(nameof(Info), typeof(QuantInfoViewModel), typeof(QuantInfoButton), new PropertyMetadata(null));

    public QuantInfoButton() => InitializeComponent();

    public QuantInfoViewModel? Info
    {
        get => (QuantInfoViewModel?)GetValue(InfoProperty);
        set => SetValue(InfoProperty, value);
    }
}
