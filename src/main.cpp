#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/core/utility.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <torch/torch.h>

#include <dataset/coco_dataset.h>
#include <training.h>
#include <utils/transforms.h>

namespace fs = std::filesystem;

namespace {

struct Config
{
	SegmentationModelOptions model;
	std::string backbone_name;
	std::vector<int> categories;
	int epochs = 15;
	int batch_size = 2;
	int workers = 4;
	double lr = 0.01;
	fs::path output;
	bool show = false;
	bool force_cpu = false;
};

torch::Device selectDevice(bool force_cpu)
{
	if (!force_cpu && torch::cuda::is_available())
	{
		std::cout << "CUDA available! Running on GPU." << std::endl;
		return torch::Device(torch::kCUDA);
	}
	std::cout << "Running on CPU." << std::endl;
	return torch::Device(torch::kCPU);
}

std::vector<int> parseCategories(const std::string& text)
{
	std::vector<int> categories;
	std::stringstream stream(text);
	for (std::string item; std::getline(stream, item, ',');)
		categories.push_back(std::stoi(item));
	if (categories.empty())
		throw std::invalid_argument("--categories must list at least one COCO category id");
	return categories;
}

// Same palette as the PASCAL VOC devkit: stable, distinct colors per class index (BGR order).
cv::Vec3b classColor(int label)
{
	uchar r = 0, g = 0, b = 0;
	for (int i = 0; i < 8; ++i, label >>= 3)
	{
		r |= ((label >> 0) & 1) << (7 - i);
		g |= ((label >> 1) & 1) << (7 - i);
		b |= ((label >> 2) & 1) << (7 - i);
	}
	return { b, g, r };
}

void training(const fs::path& data_dir, Config config)
{
	const torch::Device device = selectDevice(config.force_cpu);

	if (config.model.backbone_weights.empty())
	{
		const std::string default_weights = config.backbone_name + "_Python.pt";
		if (fs::exists(default_weights))
			config.model.backbone_weights = default_weights;
		else
			std::cout << "WARNING: " << default_weights << " not found, the backbone starts from random weights.\n"
				<< "         Run tools/convert.py to export ImageNet weights (see README)." << std::endl;
	}
	else if (!fs::exists(config.model.backbone_weights))
	{
		throw std::runtime_error("backbone weights not found: " + config.model.backbone_weights);
	}

	COCODataSetOptions train_options;
	train_options.annotation_file = data_dir / "annotations" / "instances_train2017.json";
	train_options.image_root = data_dir / "train2017";
	train_options.categories = config.categories;
	train_options.augment = true;

	COCODataSetOptions val_options = train_options;
	val_options.annotation_file = data_dir / "annotations" / "instances_val2017.json";
	val_options.image_root = data_dir / "val2017";
	val_options.augment = false;

	COCODataSet train_set(train_options), val_set(val_options);
	const int64_t num_classes = train_set.num_classes();
	const size_t train_size = train_set.size().value();
	const size_t val_size = val_set.size().value();
	std::cout << "train images: " << train_size << "  val images: " << val_size << "  classes: " << num_classes << std::endl;
	if (train_size < static_cast<size_t>(config.batch_size))
		throw std::runtime_error("not enough training images with the requested categories for one batch");

	// BatchNorm cannot train on a single sample (the ASPP pooling branch is 1x1),
	// so an incomplete last training batch is dropped.
	const auto loader_options = torch::data::DataLoaderOptions().batch_size(config.batch_size).workers(config.workers);
	auto train_loader = torch::data::make_data_loader<torch::data::samplers::RandomSampler>(
		train_set.map(torch::data::transforms::Stack<>()), torch::data::DataLoaderOptions(loader_options).drop_last(true));
	auto val_loader = torch::data::make_data_loader<torch::data::samplers::SequentialSampler>(
		val_set.map(torch::data::transforms::Stack<>()), loader_options);

	config.model.num_classes = num_classes;
	SegmentationModel segnet(config.model);
	segnet->to(device);

	torch::optim::SGD optimizer(segnet->parameters(),
		torch::optim::SGDOptions(config.lr).momentum(0.9).weight_decay(1e-4));

	const auto iters_per_epoch = static_cast<int64_t>(train_size / config.batch_size);
	PolyLR lr_scheduler(optimizer, iters_per_epoch * config.epochs);

	fs::create_directories(config.output);
	const auto start = std::chrono::steady_clock::now();

	for (int epoch = 0; epoch < config.epochs; ++epoch)
	{
		train_one_epoch(segnet, device, *train_loader, optimizer, lr_scheduler, epoch, iters_per_epoch);
		if (val_size > 0)
			evaluate(segnet, device, *val_loader, num_classes);
		torch::save(segnet, (config.output / ("model_" + std::to_string(epoch) + ".pt")).string());
	}

	const auto final_path = config.output / "model_final.pt";
	torch::save(segnet, final_path.string());

	const auto minutes = std::chrono::duration_cast<std::chrono::minutes>(std::chrono::steady_clock::now() - start);
	std::cout << "Training time " << minutes.count() << " min, saved " << final_path.string() << std::endl;
}

void inference(const fs::path& image_path, const fs::path& model_path, Config config)
{
	const torch::Device device = selectDevice(config.force_cpu);

	cv::Mat image = cv::imread(image_path.string(), cv::IMREAD_COLOR);
	if (image.empty())
		throw std::runtime_error("cannot read image: " + image_path.string());
	if (!fs::exists(model_path))
		throw std::runtime_error("model not found: " + model_path.string());

	// The checkpoint holds every weight, so no separate backbone file is needed here.
	config.model.backbone_weights.clear();
	config.model.num_classes = static_cast<int64_t>(config.categories.size()) + 1;

	SegmentationModel segnet(config.model);
	torch::load(segnet, model_path.string());
	segnet->to(device);
	segnet->eval();

	// Like the torchvision reference: evaluate with the shorter side at 520 px.
	const double scale = 520.0 / std::min(image.rows, image.cols);
	cv::resize(image, image, cv::Size(), scale, scale, cv::INTER_LINEAR);

	const auto input = transforms::imageToTensor(image).unsqueeze(0).to(device);

	torch::NoGradGuard no_grad;

	const auto start = std::chrono::steady_clock::now();
	const auto out = segnet->forward(input);
	const auto pred = out.at("out").argmax(1).squeeze(0).to(torch::kU8).to(torch::kCPU).contiguous();
	const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
	std::cout << "process time " << elapsed.count() << " s" << std::endl;

	// Blend the class colors over the image; the background stays untouched.
	const cv::Mat labels(image.rows, image.cols, CV_8UC1, pred.data_ptr<uchar>());
	cv::Mat overlay = image.clone();
	for (int y = 0; y < labels.rows; ++y)
	{
		const uchar* label_row = labels.ptr<uchar>(y);
		auto* overlay_row = overlay.ptr<cv::Vec3b>(y);
		for (int x = 0; x < labels.cols; ++x)
			if (label_row[x] != 0)
				overlay_row[x] = classColor(label_row[x]);
	}
	cv::addWeighted(image, 0.4, overlay, 0.6, 0, image);

	for (size_t i = 0; i < config.categories.size(); ++i)
	{
		const int pixels = cv::countNonZero(labels == static_cast<int>(i) + 1);
		std::cout << "category " << config.categories[i] << ": " << pixels << " px" << std::endl;
	}

	if (config.output.has_parent_path())
		fs::create_directories(config.output.parent_path());
	if (!cv::imwrite(config.output.string(), image))
		throw std::runtime_error("cannot write result: " + config.output.string());
	std::cout << "saved " << config.output.string() << std::endl;

	if (config.show)
	{
		cv::imshow("Image", image);
		cv::waitKey(0);
	}
}

const cv::String keys =
	"{help h usage ?   |           | print this message}"
	"{@mode            |           | train or inference}"
	"{@input           |           | train: COCO dataset root folder / inference: image path}"
	"{@model_path      |           | inference only: trained model (e.g. model_final.pt)}"
	"{arch             | deeplabv3 | segmentation head: deeplabv3 or fcn}"
	"{backbone         | resnet101 | resnet50 or resnet101}"
	"{backbone-weights |           | backbone exported by tools/convert.py (default: ./<backbone>_Python.pt if present)}"
	"{categories       | 17,18     | COCO category ids to segment, mapped to labels 1..N (17=cat, 18=dog)}"
	"{no-aux           |           | disable the auxiliary classifier / loss}"
	"{epochs           | 15        | train: number of epochs}"
	"{batch-size       | 2         | train: batch size}"
	"{workers          | 4         | train: data loader threads}"
	"{lr               | 0.01      | train: initial learning rate}"
	"{output o         |           | train: checkpoint folder (default: .) / inference: result image (default: result.png)}"
	"{show             |           | inference: also display the result in a window}"
	"{cpu              |           | do not use CUDA even if it is available}";

} // namespace

int main(int argc, char* argv[])
{
	try
	{
		cv::CommandLineParser parser(argc, argv, keys);
		parser.about("LibTorch semantic segmentation example (DeepLabV3 / FCN on MS COCO)");

		if (parser.has("help") || argc == 1)
		{
			parser.printMessage();
			return EXIT_SUCCESS;
		}

		const auto mode = parser.get<cv::String>("@mode");
		const auto input = parser.get<cv::String>("@input");
		const auto model_path = parser.get<cv::String>("@model_path");

		Config config;
		config.backbone_name = parser.get<cv::String>("backbone");
		config.model.architecture = parseArchitecture(parser.get<cv::String>("arch"));
		config.model.backbone = parseBackbone(config.backbone_name);
		config.model.backbone_weights = parser.get<cv::String>("backbone-weights");
		config.model.aux_loss = !parser.has("no-aux");
		config.categories = parseCategories(parser.get<cv::String>("categories"));
		config.epochs = parser.get<int>("epochs");
		config.batch_size = parser.get<int>("batch-size");
		config.workers = parser.get<int>("workers");
		config.lr = parser.get<double>("lr");
		config.show = parser.has("show");
		config.force_cpu = parser.has("cpu");
		const auto output = parser.get<cv::String>("output");

		if (!parser.check())
		{
			parser.printErrors();
			return EXIT_FAILURE;
		}
		if (config.epochs < 1 || config.batch_size < 2 || config.workers < 0)
			throw std::invalid_argument("--epochs must be >= 1, --batch-size >= 2 and --workers >= 0");

		if (mode == "train" && !input.empty())
		{
			config.output = output.empty() ? "." : output;
			training(input, config);
		}
		else if (mode == "inference" && !input.empty() && !model_path.empty())
		{
			config.output = output.empty() ? "result.png" : output;
			inference(input, model_path, config);
		}
		else
		{
			std::cerr << "Usage: " << argv[0] << " train <coco_root> [options]\n"
				<< "       " << argv[0] << " inference <image> <model.pt> [options]\n"
				<< "Run with --help for the list of options." << std::endl;
			return EXIT_FAILURE;
		}
	}
	catch (const std::exception& ex)
	{
		std::cerr << "error: " << ex.what() << std::endl;
		return EXIT_FAILURE;
	}

	return EXIT_SUCCESS;
}
